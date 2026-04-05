from fastapi import FastAPI
import requests

app = FastAPI()

NEWS_API_KEY = "your_api_key_here"

@app.get("/")
def home():
    return {"message": "Notiantes API running"}

@app.get("/briefing")
def get_news(topic: str = "technology"):
    url = f"https://newsapi.org/v2/everything?q={topic}&apiKey={NEWS_API_KEY}"
    response = requests.get(url).json()

    articles = response.get("articles", [])[:5]

    summaries = []
    for a in articles:
        summaries.append(a["title"])

    return {
        "topic": topic,
        "headlines": summaries
    }

def news_agent(topic):
    # fetch news
    url = f"https://newsapi.org/v2/everything?q={topic}&apiKey={NEWS_API_KEY}"
    response = requests.get(url).json()
    return response.get("articles", [])[:5]

def analyst_agent(articles):
    # summarize (for now just titles)
    return [a["title"] for a in articles]

@app.get("/briefing")
def get_news(topic: str = "technology"):
    articles = news_agent(topic)
    summary = analyst_agent(articles)

    return {
        "topic": topic,
        "summary": summary
    }