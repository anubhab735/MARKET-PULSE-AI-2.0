
import pandas as pd
from pathlib import Path

DATA_FOLDER = Path(__file__).resolve().parent / "data"

# Popular Indian companies to show first
INDIA_PRIORITY = [
    "RELIANCE", "TCS", "HDFCBANK", "ICICIBANK",
    "INFY", "SBIN", "ITC", "BHARTIARTL",
    "LT", "HINDUNILVR", "BAJFINANCE", "WIPRO",
    "KOTAKBANK", "AXISBANK", "MARUTI",
    "TATAMOTORS", "TATASTEEL", "SUNPHARMA",
    "HCLTECH", "ADANIENT", "ADANIPORTS",
    "NTPC", "POWERGRID", "ONGC", "TITAN",
    "ASIANPAINT", "ULTRACEMCO", "JSWSTEEL",
    "NESTLEIND", "TECHM", "COALINDIA",
    "INDUSINDBK", "BAJAJFINSV", "M&M",
    "TATACONSUM", "GRASIM", "DRREDDY",
    "CIPLA", "DIVISLAB", "APOLLOHOSP"
]

# Popular US companies to show first
USA_PRIORITY = [
    "AAPL", "MSFT", "GOOGL", "GOOG", "AMZN",
    "NVDA", "META", "TSLA", "BRK-B", "JPM",
    "V", "WMT", "LLY", "AVGO", "ORCL",
    "MA", "XOM", "COST", "NFLX", "JNJ",
    "PG", "HD", "ABBV", "BAC", "KO",
    "CRM", "CVX", "AMD", "MRK", "PEP",
    "ADBE", "CSCO", "ACN", "MCD", "TMO",
    "LIN", "IBM", "QCOM", "INTU", "DIS"
]


def find_file(names):
    for name in names:
        path = DATA_FOLDER / name
        if path.exists():
            return path

    raise FileNotFoundError(
        f"Could not find any of these files: {names}"
    )


def create_indian_list():

    file = find_file(["EQUITY_L.csv"])

    df = pd.read_csv(file, encoding="utf-8-sig")

    df.columns = df.columns.str.strip()

    df = df[df["SERIES"] == "EQ"].copy()

    df = df[["NAME OF COMPANY", "SYMBOL"]].copy()

    df.columns = ["Company", "Symbol"]

    df["YahooTicker"] = df["Symbol"].astype(str) + ".NS"

    df["Priority"] = df["Symbol"].isin(INDIA_PRIORITY)

    df["Order"] = df["Symbol"].apply(
        lambda x: INDIA_PRIORITY.index(x)
        if x in INDIA_PRIORITY else 9999
    )

    df = df.sort_values(
        ["Priority", "Order", "Company"],
        ascending=[False, True, True]
    )

    df = df.drop_duplicates(subset="Symbol")

    df = df.head(500)

    df = df.drop(columns=["Priority", "Order"])

    df.to_csv(
        DATA_FOLDER / "india_stocks.csv",
        index=False
    )

    print("Indian companies:", len(df))
    print("TCS included:", "TCS" in df["Symbol"].values)


def create_usa_list():

    nasdaq_file = find_file(
        ["nasdaqlisted.txt", "nasdaqlisted"]
    )

    other_file = find_file(
        ["otherlisted.txt", "otherlisted"]
    )

    nasdaq = pd.read_csv(
        nasdaq_file,
        sep="|",
        encoding="utf-8-sig"
    )

    other = pd.read_csv(
        other_file,
        sep="|",
        encoding="utf-8-sig"
    )

    nasdaq = nasdaq[
        (nasdaq["Test Issue"] == "N") &
        (nasdaq["ETF"] == "N")
    ].copy()

    other = other[
        (other["Test Issue"] == "N") &
        (other["ETF"] == "N")
    ].copy()

    nasdaq = nasdaq[["Symbol", "Security Name"]]

    other = other[["ACT Symbol", "Security Name"]]

    other.columns = ["Symbol", "Security Name"]

    df = pd.concat(
        [nasdaq, other],
        ignore_index=True
    )

    df = df.drop_duplicates(subset="Symbol")

    df = df[
        df["Symbol"].notna() &
        df["Security Name"].notna()
    ].copy()

    df["Company"] = df["Security Name"].str.replace(
        r"\s+(Common Stock|Ordinary Shares|Class [A-Z] Common Stock)$",
        "",
        regex=True
    )

    df["YahooTicker"] = df["Symbol"].str.replace(
        ".", "-", regex=False
    )

    df["Priority"] = df["Symbol"].isin(USA_PRIORITY)

    df["Order"] = df["Symbol"].apply(
        lambda x: USA_PRIORITY.index(x)
        if x in USA_PRIORITY else 9999
    )

    df = df.sort_values(
        ["Priority", "Order", "Company"],
        ascending=[False, True, True]
    )

    df = df.head(500)

    df = df[["Company", "Symbol", "YahooTicker"]]

    df.to_csv(
        DATA_FOLDER / "usa_stocks.csv",
        index=False
    )

    print("US companies:", len(df))


if __name__ == "__main__":

    print("Creating improved company lists...")
    create_indian_list()
    create_usa_list()

    print("\nCompany lists updated successfully!")
