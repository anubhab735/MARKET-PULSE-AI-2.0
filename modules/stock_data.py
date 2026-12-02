import yfinance as yf
import pandas as pd
from pathlib import Path

DATA_FOLDER = Path(__file__).resolve().parent.parent / "data"


def load_indian_companies():
    return pd.read_csv(DATA_FOLDER / "india_stocks.csv")


def load_us_companies():
    return pd.read_csv(DATA_FOLDER / "usa_stocks.csv")


def get_company_options(market):
    companies = load_indian_companies() if market.lower() in ["india", "indian"] else load_us_companies()
    return companies["Company"].dropna().tolist()


def load_all_stocks():
    stocks = {}
    for filename in ["india_stocks.csv", "usa_stocks.csv"]:
        file = DATA_FOLDER / filename
        if file.exists():
            df = pd.read_csv(file)
            for _, row in df.iterrows():
                stocks[row["Company"]] = row["YahooTicker"]
    return stocks


STOCKS = load_all_stocks()


def get_stock_data(company_name, period="1y", market=None):
    if market:
        companies = load_indian_companies() if market.lower() in ["india", "indian"] else load_us_companies()
        match = companies[companies["Company"] == company_name]
    else:
        match = None
        for filename in ["india_stocks.csv", "usa_stocks.csv"]:
            file = DATA_FOLDER / filename
            if not file.exists():
                continue
            companies = pd.read_csv(file)
            found = companies[companies["Company"] == company_name]
            if not found.empty:
                match = found
                break

    if match is None or match.empty:
        raise ValueError("Company not found in the company CSV files.")

    ticker = match.iloc[0]["YahooTicker"]
    data = yf.Ticker(ticker).history(period=period)

    if data.empty:
        raise ValueError(f"No historical data available for {company_name} ({ticker}).")

    return data[["Open", "High", "Low", "Close", "Volume"]].dropna()
