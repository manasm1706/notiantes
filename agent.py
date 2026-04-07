import os
import httpx
import feedparser
from dotenv import load_dotenv
from dateutil import parser
from datetime import datetime, timedelta, timezone

from google.adk import Agent
from google.adk.agents import SequentialAgent
from google.adk.tools.tool_context import ToolContext

from google.oauth2.credentials import Credentials
from google_auth_oauthlib.flow import InstalledAppFlow
from google.auth.transport.requests import Request
from googleapiclient.discovery import build

import pickle

load_dotenv()

PROJECT_ID = os.getenv("PROJECT_ID")
MODEL_NAME = os.getenv("MODEL", "gemini-2.5-flash")
NEWS_API_KEY = os.getenv("NEWS_API_KEY")

USER_EMAIL = "mungekarmanas@gmail.com"

SCOPES = ["https://www.googleapis.com/auth/calendar"]


# ─────────────────────────────────────────────
# HELPERS
# ─────────────────────────────────────────────

def parse_date_safe(date_str):
    try:
        dt = parser.parse(date_str)
        if dt.tzinfo is not None:
            dt = dt.astimezone(timezone.utc)
        return dt.replace(tzinfo=None)
    except:
        return datetime.min

from datetime import datetime, timedelta

def parse_time_to_iso(user_input: str) -> str:
    now = datetime.now()
    text = user_input.lower()

    # ---- HANDLE RELATIVE DAYS ----
    if "day after tomorrow" in text:
        base_date = now + timedelta(days=2)
        text = text.replace("day after tomorrow", "")
    elif "tomorrow" in text:
        base_date = now + timedelta(days=1)
        text = text.replace("tomorrow", "")
    elif "today" in text:
        base_date = now
        text = text.replace("today", "")
    else:
        base_date = now

    # ---- TRY PARSING TIME ----
    try:
        parsed = parser.parse(text, default=base_date)
    except:
        # fallback if parsing fails
        parsed = base_date.replace(hour=12, minute=0, second=0)

    return parsed.isoformat()


def get_calendar_service():
    """
    OAuth2 flow for Calendar API.
    First run: opens browser → user grants access → saves token.pickle.
    Subsequent runs: loads token.pickle silently.
    """
    creds = None
    if os.path.exists("token.pickle"):
        with open("token.pickle", "rb") as token:
            creds = pickle.load(token)

    if not creds or not creds.valid:
        if creds and creds.expired and creds.refresh_token:
            creds.refresh(Request())
        else:
            # credentials.json = OAuth client secret downloaded from Google Cloud Console
            flow = InstalledAppFlow.from_client_secrets_file("credentials.json", SCOPES)

            flow.redirect_uri = "urn:ietf:wg:oauth:2.0:oob"

            auth_url, _ = flow.authorization_url(
                prompt='consent',
                access_type='offline'
            )

            print("\n🔐 Open this URL in your browser:\n")
            print(auth_url)

            code = input("\nPaste the authorization code here:\n")

            flow.fetch_token(code=code)

            creds = flow.credentials
        with open("token.pickle", "wb") as token:
            pickle.dump(creds, token)

    return build("calendar", "v3", credentials=creds)


# ─────────────────────────────────────────────
# TOOL: fetch_news  (Scout)
# ─────────────────────────────────────────────

def fetch_news(tool_context: ToolContext, query: str) -> dict:
    articles = []

    # -------- GNEWS (PRIMARY) --------
    try:
        gnews_url = "https://gnews.io/api/v4/search"
        gnews_params = {
            "q": query,
            "lang": "en",
            "max": 5,
            "token": os.getenv("GNEWS_API_KEY")
        }
        res = httpx.get(gnews_url, params=gnews_params, timeout=10)
        data = res.json()
        for a in data.get("articles", []):
            articles.append({
                "title": a.get("title"),
                "url": a.get("url"),
                "source": a.get("source", {}).get("name"),
                "publishedAt": a.get("publishedAt"),
                "description": a.get("description", "")
            })
    except:
        pass

    # -------- NEWSAPI (BACKUP) --------
    try:
        newsapi_url = "https://newsapi.org/v2/top-headlines"
        newsapi_params = {
            "q": query,
            "pageSize": 5,
            "language": "en",
            "apiKey": NEWS_API_KEY
        }
        res = httpx.get(newsapi_url, params=newsapi_params, timeout=10)
        data = res.json()
        for a in data.get("articles", []):
            articles.append({
                "title": a.get("title"),
                "url": a.get("url"),
                "source": a.get("source", {}).get("name"),
                "publishedAt": a.get("publishedAt"),
                "description": a.get("description", "")
            })
    except:
        pass

    # -------- RSS (BONUS SOURCE) --------
    try:
        rss_url = f"https://news.google.com/rss/search?q={query}"
        feed = feedparser.parse(rss_url)
        for entry in feed.entries[:5]:
            articles.append({
                "title": entry.title,
                "url": entry.link,
                "source": "Google RSS",
                "publishedAt": entry.get("published", ""),
                "description": entry.get("summary", "")
            })
    except:
        pass

    # -------- NEWSDATA (BACKUP 1) --------
    try:
        newsdata_url = "https://newsdata.io/api/1/news"
        newsdata_params = {
            "apikey": os.getenv("NEWSDATA_API_KEY"),
            "q": query,
            "language": "en"
        }
        res = httpx.get(newsdata_url, params=newsdata_params, timeout=10)
        data = res.json()
        for a in data.get("results", [])[:5]:
            articles.append({
                "title": a.get("title"),
                "url": a.get("link"),
                "source": a.get("source_id"),
                "publishedAt": a.get("pubDate"),
                "description": a.get("description", "")
            })
    except:
        pass

    # -------- CLEAN + DEDUP --------
    seen = set()
    cleaned = []
    for a in articles:
        title = a.get("title")
        if not title or len(title) < 10:
            continue
        key = title.lower().strip()
        if key in seen:
            continue
        seen.add(key)
        cleaned.append(a)

    # -------- SORT BY TIME --------
    cleaned = sorted(
        cleaned,
        key=lambda x: parse_date_safe(x.get("publishedAt", "")),
        reverse=True
    )

    final = cleaned[:10]
    tool_context.state["RAW_ARTICLES"] = final
    # FIX 1: also write a plain-text block so every downstream agent
    # can read articles even if state lookup fails in their context
    tool_context.state["ARTICLES_TEXT"] = _articles_to_text(final)

    return {"status": "ok", "count": len(final), "articles": final}

def _articles_to_text(articles: list) -> str:
    lines = []
    for i, a in enumerate(articles, 1):
        desc = a.get("description") or ""

        lines.append(
            f"{i}. TITLE: {a.get('title', 'N/A')}\n"
            f"   SOURCE: {a.get('source', 'N/A')}\n"
            f"   DATE: {a.get('publishedAt', 'N/A')}\n"
            f"   URL: {a.get('url', 'N/A')}\n"
            f"   DESC: {desc[:200]}"
        )
    return "\n\n".join(lines)


# ─────────────────────────────────────────────
# TOOL: process_titles  (Title Crafter)
# FIX 2: crafter now has a real tool that reads + writes state
# ─────────────────────────────────────────────

def process_titles(tool_context: ToolContext) -> dict:
    """
    Read RAW_ARTICLES from state, clean titles, write PROCESSED_ARTICLES back.
    This is what was missing — crafter had no tool so it couldn't touch state.
    """
    articles = tool_context.state.get("RAW_ARTICLES", [])
    if not articles:
        return {"status": "error", "message": "RAW_ARTICLES not found in state"}

    processed = []
    for a in articles:
        title = a.get("title", "")
        # Strip source suffixes like " - Reuters", " | TechCrunch"
        for sep in [" - ", " | ", " – ", " — "]:
            if sep in title:
                title = title.split(sep)[0].strip()
        # Truncate very long titles
        if len(title) > 100:
            title = title[:97] + "..."
        processed.append({**a, "clean_title": title})

    tool_context.state["PROCESSED_ARTICLES"] = processed
    tool_context.state["ARTICLES_TEXT"] = _articles_to_text(processed)
    return {"status": "ok", "count": len(processed)}


# ─────────────────────────────────────────────
# TOOL: generate_summaries  (Summariser)
# FIX 3: summariser now has a real tool that reads + writes state
# ─────────────────────────────────────────────

def generate_summaries(tool_context: ToolContext) -> dict:
    """
    Read PROCESSED_ARTICLES, attach a placeholder summary field so the
    Gemini agent has a structured object to fill in. The agent's instruction
    then fills `summary` for each entry using its LLM reasoning.
    This bridges the gap between tool state and LLM generation.
    """
    articles = tool_context.state.get("PROCESSED_ARTICLES", [])
    if not articles:
        # Fallback to RAW_ARTICLES if crafter didn't run
        articles = tool_context.state.get("RAW_ARTICLES", [])

    if not articles:
        return {"status": "error", "message": "No articles found in state"}

    # Attach empty summary field — the agent instruction fills this via LLM
    with_summaries = [{**a, "summary": ""} for a in articles]
    tool_context.state["SUMMARISED_ARTICLES"] = with_summaries
    return {
        "status": "ok",
        "count": len(with_summaries),
        "articles_for_summary": with_summaries
    }


# ─────────────────────────────────────────────
# TOOL: get_user_prefs  (Judge)
# ─────────────────────────────────────────────

def get_user_prefs(tool_context: ToolContext, user_id: str = "default_user") -> dict:
    prefs = ["AI", "Tech"]
    tool_context.state["USER_PREFS"] = prefs
    return {"preferences": prefs}


# ─────────────────────────────────────────────
# TOOL: create_calendar_event  (Orchestrator)
# FIX 4: switched from service account to OAuth2
# ─────────────────────────────────────────────

def create_calendar_event(tool_context: ToolContext, title: str, datetime_str: str) -> dict:
    try:
        service = get_calendar_service()

        start_time = datetime.fromisoformat(datetime_str)
        end_time = start_time + timedelta(minutes=30)

        print("FINAL DATETIME RECEIVED:", datetime_str)

        articles = tool_context.state.get("RAW_ARTICLES", [])

        top_articles = articles[:3]

        description = f"📰 Top News on {title}\n\n"

        for i, a in enumerate(top_articles, 1):
            description += f"🔥 {i}. {a.get('clean_title', a.get('title'))}\n"
            description += f"{a.get('summary', '')}\n"
            description += f"🔗 {a.get('url')}\n\n"

        description += "⚡ Generated by AI News Agent"

        event = {
            "summary": title,
            "description": description,
            "start": {
                "dateTime": start_time.isoformat() + "+05:30",
                "timeZone": "Asia/Kolkata",
            },
            "end": {
                "dateTime": end_time.isoformat() + "+05:30",
                "timeZone": "Asia/Kolkata",
            },
        }
        event_result = service.events().insert(
            calendarId="primary",
            body=event
        ).execute()

        print("EVENT CREATED:", event_result)

        return {
            "status": "success",
            "event": title,
            "time": start_time.isoformat(),
            "link": event_result.get("htmlLink")
        }
    except Exception as e:
        print("CALENDAR ERROR:", str(e))
        return {"status": "error", "message": str(e)}

def convert_time(tool_context: ToolContext, user_input: str) -> dict:
    iso = parse_time_to_iso(user_input)
    tool_context.state["PARSED_TIME"] = iso
    return {"datetime": iso}

# ─────────────────────────────────────────────
# AGENTS
# ─────────────────────────────────────────────

scout = Agent(
    name="news_scout",
    model=MODEL_NAME,
    instruction="""
    You are the News Scout.
    Extract the topic from the user's input.
    Call the fetch_news tool with that topic as the query.
    Do NOT fabricate articles.
    Only use data returned by the tool.
    Store results happen automatically inside the tool.
    After the tool returns, confirm how many articles were found.
    """,
    tools=[fetch_news]
)

# FIX 5: crafter now has process_titles tool so it can actually write state
crafter = Agent(
    name="title_crafter",
    model=MODEL_NAME,
    instruction="""
    You are the Title Crafter.
    Call the process_titles tool immediately — no exceptions.
    The tool reads RAW_ARTICLES, cleans the headlines, and saves PROCESSED_ARTICLES.
    After the tool returns, do not output anything.
    """,
    tools=[process_titles]
)

# FIX 6: summariser now has generate_summaries tool + explicit instruction
# to write summaries back into state via the tool
summariser = Agent(
    name="summariser",
    model=MODEL_NAME,
    instruction="""
    You are the Summariser.
    Step 1: Call the generate_summaries tool. It returns the list of articles.
    Step 2: For each article in the returned list, write a 2-sentence summary:
        Sentence 1 — What happened (context + update)
        Sentence 2 — Why it matters (impact)
    Step 3: Store the summaries back in state as SUMMARISED_ARTICLES by calling
            generate_summaries again if needed, or output the completed articles list.
    Do not show output to the user.
    """,
    tools=[generate_summaries]
)

judge = Agent(
    name="insight_judge",
    model=MODEL_NAME,
    # FIX 7: judge now reads from ARTICLES_TEXT (plain string fallback)
    # AND from SUMMARISED_ARTICLES / PROCESSED_ARTICLES / RAW_ARTICLES
    # so it always has data regardless of which state key was written
    instruction="""
    You are the Insight Judge.
    First call get_user_prefs to load user preferences.

    Then read the articles from state in this priority order:
    1. SUMMARISED_ARTICLES
    2. PROCESSED_ARTICLES
    3. RAW_ARTICLES
    4. ARTICLES_TEXT (plain text fallback — always available)

    Use whichever has data. ARTICLES_TEXT is always populated by the Scout.

    Rank articles by importance. Output EXACTLY this format:

    🔥 MOST IMPORTANT:
    [Clean title]
    [2-sentence summary or description]
    [Source] · [Date]

    📰 OTHER NEWS:
    • [Title] — [Source]
    • [Title] — [Source]
    (list remaining articles)

    🔍 INSIGHTS:
    • [Key trend or pattern across these articles]
    • [Notable development worth watching]
    • [Actionable takeaway for the reader]

    Never show raw JSON. Never show state variable names.
    If no articles are available say: "No recent articles found for this topic."
    """,
    tools=[get_user_prefs]
)

news_pipeline = SequentialAgent(
    name="news_pipeline",
    sub_agents=[scout, crafter, summariser, judge]
)

root_agent = Agent(
    name="notiantes_orchestrator",
    model=MODEL_NAME,
    instruction="""
    You are the Notiantes orchestrator.

    Detect user intent:

    INTENT = NEWS:
    User wants news, updates, headlines, or topic information.
    → Pass the full query to news_pipeline.
    → Return only the final formatted output from insight_judge.
    → Never show intermediate steps or raw data.

    INTENT = REMINDER:
    User wants to set a reminder or calendar event.

    → Extract:
        topic (what)
        raw_time_text (when)

    → IMPORTANT:
    DO NOT generate datetime manually.

    → ALWAYS call convert_time tool before creating reminder
    → Use returned datetime

    → Confirm with user:
    📅 Got it! Create a reminder for '[topic]' at [datetime_str]? (yes/no)

    → If user says yes:
    call create_calendar_event(title=topic, datetime_str=datetime_str)

    → Show:
    ✅ Reminder set: [title]
    🕐 Time: [datetime_str]
🔗 [calendar link]
    Never show raw data or JSON.
    Never output intermediate agent steps.
    """,
    sub_agents=[news_pipeline],
    tools=[create_calendar_event, convert_time]
)