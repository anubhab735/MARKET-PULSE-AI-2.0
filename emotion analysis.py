
import pandas as pd
import re


# Emotion keyword dictionary
EMOTION_WORDS = {

    "Joy": [
        "success", "profit", "growth", "gain", "strong",
        "excellent", "positive", "record", "surge",
        "rise", "improve", "breakthrough", "win",
        "recovery", "boost", "benefit"
    ],

    "Trust": [
        "trust", "confidence", "reliable", "stable",
        "secure", "support", "partnership", "approved",
        "agreement", "invest", "commitment", "strong"
    ],

    "Fear": [
        "risk", "crisis", "uncertain", "warning",
        "threat", "concern", "fear", "crash",
        "collapse", "weakness", "danger", "volatile"
    ],

    "Anger": [
        "fraud", "scandal", "lawsuit", "protest",
        "angry", "dispute", "accusation", "corruption",
        "controversy", "complaint"
    ],

    "Sadness": [
        "loss", "decline", "fall", "failure",
        "bankruptcy", "layoff", "shutdown",
        "disappointing", "recession", "drop",
        "negative", "decrease"
    ],

    "Surprise": [
        "unexpected", "surprise", "sudden",
        "shocking", "unprecedented", "breakthrough",
        "unexpectedly", "record"
    ],

    "Disgust": [
        "scam", "fraud", "corruption", "misconduct",
        "cheating", "abuse", "illegal", "manipulation"
    ],

    "Anticipation": [
        "future", "expected", "forecast", "upcoming",
        "launch", "plan", "target", "opportunity",
        "potential", "outlook", "expansion", "expected"
    ]
}


def analyze_emotions(news_df):

    if news_df is None or news_df.empty:
        return pd.DataFrame()

    emotion_results = []

    for _, article in news_df.iterrows():

        headline = str(article.get("Headline", ""))

        words = re.findall(
            r"\b[a-zA-Z]+\b",
            headline.lower()
        )

        word_count = len(words)

        result = {
            "Headline": headline
        }

        for emotion, keywords in EMOTION_WORDS.items():

            count = sum(
                1 for word in words
                if word in keywords
            )

            result[emotion] = count

        result["Total Emotion Words"] = sum(
            result[emotion]
            for emotion in EMOTION_WORDS
        )

        emotion_results.append(result)

    return pd.DataFrame(emotion_results)


def get_emotion_summary(emotion_df):

    if emotion_df is None or emotion_df.empty:
        return None

    emotion_columns = list(EMOTION_WORDS.keys())

    totals = emotion_df[emotion_columns].sum()

    if totals.sum() == 0:

        dominant_emotion = "No clear emotion"

    else:

        dominant_emotion = totals.idxmax()

    return {
        "Dominant Emotion": dominant_emotion,
        "Emotion Scores": totals
    }
