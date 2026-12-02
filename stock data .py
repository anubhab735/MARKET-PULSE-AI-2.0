
import yfinance as yf
import pandas as pd
from pathlib import Path

# Location of the data folder
DATA_FOLDER = Path(__file__).resolve().parent.parent / "data"


# Load Indian companies
def load_indian_companies():
    file = DATA_FOLDER / "india_stocks.csv"
    return pd.read_csv(file)


# Load US companies
def load_us_companies():
    file = DATA_FOLDER / "usa_stocks.csv"
    return pd.read_csv(file)


# Get company names for the dropdown
def get_company_options(market):
    if market.lower() in ["india", "indian"]:
        companies = load_indian_companies()
    else:
        companies = load_us_companies()

    return companies["Company"].dropna().tolist()


# Create a company-to-ticker dictionary
def load_all_stocks():
    stocks = {}

    for filename in ["india_stocks.csv", "usa_stocks.csv"]:
        file = DATA_FOLDER / filename
        df = pd.read_csv(file)

        for _, row in df.iterrows():
            stocks[row["Company"]] = row["YahooTicker"]

    return stocks


STOCKS = load_all_stocks()


# Download historical stock data
def get_stock_data(company_name, period="1y", market=None):

    if market:
        if market.lower() in ["india", "indian"]:
            companies = load_indian_companies()
        else:
            companies = load_us_companies()

        match = companies[companies["Company"] == company_name]

    else:
        match = None

        for filename in ["india_stocks.csv", "usa_stocks.csv"]:
            companies = pd.read_csv(DATA_FOLDER / filename)
            found = companies[companies["Company"] == company_name]

            if not found.empty:
                match = found
                break

    if match is None or match.empty:
        raise ValueError("Company not found!")

    ticker = match.iloc[0]["YahooTicker"]

    stock = yf.Ticker(ticker)
    data = stock.history(period=period)

    if data.empty:
        raise ValueError(
            f"No historical data available for {company_name} ({ticker})."
        )

    columns = ["Open", "High", "Low", "Close", "Volume"]
    data = data[columns].dropna()

    return data
