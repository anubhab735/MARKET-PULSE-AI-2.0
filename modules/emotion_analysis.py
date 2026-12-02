import pandas as pd
import re

EMOTION_WORDS = {
    "Joy": ["success", "profit", "growth", "gain", "strong", "excellent", "positive", "record", "surge", "rise", "improve", "breakthrough", "win", "recovery", "boost", "benefit"],
    "Trust": ["trust", "confidence", "reliable", "stable", "secure", "support", "partnership", "approved", "agreement", "invest", "commitment", "strong"],
    "Fear": ["risk", "crisis", "uncertain", "warning", "threat", "concern", "fear", "crash", "collapse", "weakness", "danger", "volatile"],
    "Anger": ["fraud", "scandal", "lawsuit", "protest", "angry", "dispute", "accusation", "corruption", "controversy", "complaint"],
    "Sadness": ["loss", "decline", "fall", "failure", "bankruptcy", "layoff", "shutdown", "disappointing", "recession", "drop", "negative", "decrease"],
    "Surprise": ["unexpected", "surprise", "sudden", "shocking", "unprecedented", "breakthrough", "unexpectedly", "record"],
    "Disgust": ["scam", "fraud", "corruption", "misconduct", "cheating", "abuse", "illegal", "manipulation"],
    "Anticipation": ["future", "expected", "forecast", "upcoming", "launch", "plan", "target", "opportunity", "potential", "outlook", "expansion"]
}


def analyze_emotions(news_df):
    if news_df is None or news_df.empty:
        return pd.DataFrame()
    rows = []
    for _, article in news_df.iterrows():
        headline = str(article.get("Headline", ""))
        words = re.findall(r"\b[a-zA-Z]+\b", headline.lower())
        row = {"Headline": headline}
        for emotion, keywords in EMOTION_WORDS.items():
            row[emotion] = sum(1 for word in words if word in keywords)
        row["Total Emotion Words"] = sum(row[e] for e in EMOTION_WORDS)
        rows.append(row)
    return pd.DataFrame(rows)


def get_emotion_summary(emotion_df):
    if emotion_df is None or emotion_df.empty:
        return None
    totals = emotion_df[list(EMOTION_WORDS.keys())].sum()
    return {"Dominant Emotion": totals.idxmax() if totals.sum() else "No clear emotion", "Emotion Scores": totals}
