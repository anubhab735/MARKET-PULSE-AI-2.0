import feedparser
import pandas as pd
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer
from urllib.parse import quote

analyzer = SentimentIntensityAnalyzer()


def get_stock_news(company_name, market="India", limit=15):
    query = f"{company_name} stock news " + ("India" if market == "India" else "USA")
    url = "https://news.google.com/rss/search?q=" + quote(query) + "&hl=en-US&gl=US&ceid=US:en"
    feed = feedparser.parse(url)
    rows = []
    for entry in feed.entries[:limit]:
        headline = entry.get("title", "No headline")
        description = entry.get("summary", "")
        score = analyzer.polarity_scores(headline + " " + description)["compound"]
        label = "Positive" if score >= 0.05 else "Negative" if score <= -0.05 else "Neutral"
        rows.append({"Headline": headline, "Source": entry.get("source", {}).get("title", "Google News"), "Published": entry.get("published", "Date unavailable"), "Sentiment": label, "Score": round(score, 3), "Link": entry.get("link", "")})
    return pd.DataFrame(rows)


def get_sentiment_summary(news_df):
    if news_df is None or news_df.empty:
        return None
    counts = news_df["Sentiment"].value_counts()
    average = float(news_df["Score"].mean())
    overall = "Positive" if average >= 0.05 else "Negative" if average <= -0.05 else "Neutral"
    return {"Positive": int(counts.get("Positive", 0)), "Negative": int(counts.get("Negative", 0)), "Neutral": int(counts.get("Neutral", 0)), "Total": len(news_df), "Average Score": round(average, 3), "Overall Sentiment": overall}
