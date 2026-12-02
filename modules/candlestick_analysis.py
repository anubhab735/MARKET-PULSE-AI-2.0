import pandas as pd


def detect_candlestick_patterns(df):
    if df is None or df.empty:
        return pd.DataFrame()
    df = df.copy()
    df.columns = [str(col).strip().title() for col in df.columns]
    required = ["Open", "High", "Low", "Close"]
    for col in required:
        if col not in df.columns:
            raise ValueError(f"Missing required column: {col}")
        df[col] = pd.to_numeric(df[col], errors="coerce")
    df = df.dropna(subset=required).copy()
    if df.empty:
        return df
    df["Body"] = (df["Close"] - df["Open"]).abs()
    df["Range"] = df["High"] - df["Low"]
    df["Upper_Shadow"] = df["High"] - df[["Open", "Close"]].max(axis=1)
    df["Lower_Shadow"] = df[["Open", "Close"]].min(axis=1) - df["Low"]
    df["Bullish"] = df["Close"] > df["Open"]
    df["Bearish"] = df["Close"] < df["Open"]
    safe_range = df["Range"].replace(0, 1e-10)
    df["Pattern"], df["Signal"] = "No Pattern", "Neutral"
    doji = df["Body"] <= safe_range * 0.10
    df.loc[doji, ["Pattern", "Signal"]] = ["Doji", "Neutral"]
    hammer = (df["Lower_Shadow"] >= 2 * df["Body"]) & (df["Upper_Shadow"] <= df["Body"]) & (df["Body"] > 0)
    df.loc[hammer, ["Pattern", "Signal"]] = ["Hammer", "Potential Bullish"]
    star = (df["Upper_Shadow"] >= 2 * df["Body"]) & (df["Lower_Shadow"] <= df["Body"]) & (df["Body"] > 0)
    df.loc[star, ["Pattern", "Signal"]] = ["Shooting Star", "Potential Bearish"]
    prev_open, prev_close = df["Open"].shift(1), df["Close"].shift(1)
    bullish = (prev_close < prev_open) & (df["Close"] > df["Open"]) & (df["Open"] <= prev_close) & (df["Close"] >= prev_open)
    df.loc[bullish, ["Pattern", "Signal"]] = ["Bullish Engulfing", "Potential Bullish"]
    bearish = (prev_close > prev_open) & (df["Close"] < df["Open"]) & (df["Open"] >= prev_close) & (df["Close"] <= prev_open)
    df.loc[bearish, ["Pattern", "Signal"]] = ["Bearish Engulfing", "Potential Bearish"]
    morning = (df["Close"].shift(2) < df["Open"].shift(2)) & (df["Body"].shift(1) < df["Body"].shift(2) * 0.5) & (df["Close"] > df["Open"]) & (df["Close"] > (df["Open"].shift(2) + df["Close"].shift(2)) / 2)
    df.loc[morning, ["Pattern", "Signal"]] = ["Morning Star", "Potential Bullish"]
    evening = (df["Close"].shift(2) > df["Open"].shift(2)) & (df["Body"].shift(1) < df["Body"].shift(2) * 0.5) & (df["Close"] < df["Open"]) & (df["Close"] < (df["Open"].shift(2) + df["Close"].shift(2)) / 2)
    df.loc[evening, ["Pattern", "Signal"]] = ["Evening Star", "Potential Bearish"]
    return df


def get_pattern_summary(df):
    if df is None or df.empty:
        return pd.DataFrame()
    if "Pattern" not in df.columns:
        df = detect_candlestick_patterns(df)
    patterns = df[df["Pattern"] != "No Pattern"].copy()
    if patterns.empty:
        return pd.DataFrame(columns=["Date", "Pattern", "Signal", "Close"])
    cols = ["Pattern", "Signal", "Close"]
    if "Date" in patterns.columns:
        cols.insert(0, "Date")
    return patterns[cols].tail(20).iloc[::-1].reset_index(drop=True)
