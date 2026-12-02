
import feedparser
import pandas as pd
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer
from urllib.parse import quote
from datetime import datetime, timezone


analyzer = SentimentIntensityAnalyzer()


def get_stock_news(company_name, market="India", limit=15):

    search_query = f"{company_name} stock news"

    if market == "India":
        search_query += " India"
    else:
        search_query += " USA"

    url = (
        "https://news.google.com/rss/search?q="
        + quote(search_query)
        + "&hl=en-US&gl=US&ceid=US:en"
    )

    feed = feedparser.parse(url)

    news_list = []

    for entry in feed.entries[:limit]:

        headline = entry.get("title", "No headline")

        description = entry.get("summary", "")

        sentiment = analyzer.polarity_scores(
            headline + " " + description
        )

        compound = sentiment["compound"]

        if compound >= 0.05:
            label = "Positive"
        elif compound <= -0.05:
            label = "Negative"
        else:
            label = "Neutral"

        published = entry.get("published", "Date unavailable")

        source = entry.get("source", {}).get(
            "title", "Google News"
        )

        news_list.append({
            "Headline": headline,
            "Source": source,
            "Published": published,
            "Sentiment": label,
            "Score": round(compound, 3),
            "Link": entry.get("link", "")
        })

    return pd.DataFrame(news_list)


def get_sentiment_summary(news_df):

    if news_df.empty:
        return None

    positive = int(
        (news_df["Sentiment"] == "Positive").sum()
    )

    negative = int(
        (news_df["Sentiment"] == "Negative").sum()
    )

    neutral = int(
        (news_df["Sentiment"] == "Neutral").sum()
    )

    total = len(news_df)

    average_score = float(news_df["Score"].mean())

    if average_score >= 0.05:
        overall = "Positive"
    elif average_score <= -0.05:
        overall = "Negative"
    else:
        overall = "Neutral"

    return {
        "Positive": positive,
        "Negative": negative,
        "Neutral": neutral,
        "Total": total,
        "Average Score": round(average_score, 3),
        "Overall Sentiment": overall
    }
