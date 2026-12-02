import yfinance as yf
import pandas as pd
from pathlib import Path

DATA_FOLDER = Path(__file__).resolve().parent.parent / "data"

# Small built-in fallback lists keep the deployed app usable when the
# generated 500-company CSV files are not present in the repository.
INDIA_FALLBACK = [
    ("Reliance Industries Limited", "RELIANCE", "RELIANCE.NS"),
    ("Tata Consultancy Services Limited", "TCS", "TCS.NS"),
    ("HDFC Bank Limited", "HDFCBANK", "HDFCBANK.NS"),
    ("ICICI Bank Limited", "ICICIBANK", "ICICIBANK.NS"),
    ("Infosys Limited", "INFY", "INFY.NS"),
    ("State Bank of India", "SBIN", "SBIN.NS"),
    ("ITC Limited", "ITC", "ITC.NS"),
    ("Bharti Airtel Limited", "BHARTIARTL", "BHARTIARTL.NS"),
    ("Larsen & Toubro Limited", "LT", "LT.NS"),
    ("Hindustan Unilever Limited", "HINDUNILVR", "HINDUNILVR.NS"),
    ("Bajaj Finance Limited", "BAJFINANCE", "BAJFINANCE.NS"),
    ("Wipro Limited", "WIPRO", "WIPRO.NS"),
    ("Kotak Mahindra Bank Limited", "KOTAKBANK", "KOTAKBANK.NS"),
    ("Axis Bank Limited", "AXISBANK", "AXISBANK.NS"),
    ("Maruti Suzuki India Limited", "MARUTI", "MARUTI.NS"),
    ("Tata Motors Limited", "TATAMOTORS", "TATAMOTORS.NS"),
    ("Tata Steel Limited", "TATASTEEL", "TATASTEEL.NS"),
    ("Sun Pharmaceutical Industries Limited", "SUNPHARMA", "SUNPHARMA.NS"),
    ("HCL Technologies Limited", "HCLTECH", "HCLTECH.NS"),
    ("Adani Enterprises Limited", "ADANIENT", "ADANIENT.NS"),
    ("NTPC Limited", "NTPC", "NTPC.NS"),
    ("Power Grid Corporation of India Limited", "POWERGRID", "POWERGRID.NS"),
    ("Oil and Natural Gas Corporation Limited", "ONGC", "ONGC.NS"),
    ("Titan Company Limited", "TITAN", "TITAN.NS"),
    ("Asian Paints Limited", "ASIANPAINT", "ASIANPAINT.NS"),
    ("UltraTech Cement Limited", "ULTRACEMCO", "ULTRACEMCO.NS"),
    ("JSW Steel Limited", "JSWSTEEL", "JSWSTEEL.NS"),
    ("Nestle India Limited", "NESTLEIND", "NESTLEIND.NS"),
    ("Tech Mahindra Limited", "TECHM", "TECHM.NS"),
    ("Coal India Limited", "COALINDIA", "COALINDIA.NS"),
    ("IndusInd Bank Limited", "INDUSINDBK", "INDUSINDBK.NS"),
    ("Bajaj Finserv Limited", "BAJAJFINSV", "BAJAJFINSV.NS"),
    ("Mahindra & Mahindra Limited", "M&M", "M&M.NS"),
    ("Tata Consumer Products Limited", "TATACONSUM", "TATACONSUM.NS"),
    ("Grasim Industries Limited", "GRASIM", "GRASIM.NS"),
    ("Dr. Reddy's Laboratories Limited", "DRREDDY", "DRREDDY.NS"),
    ("Cipla Limited", "CIPLA", "CIPLA.NS"),
    ("Divi's Laboratories Limited", "DIVISLAB", "DIVISLAB.NS"),
    ("Apollo Hospitals Enterprise Limited", "APOLLOHOSP", "APOLLOHOSP.NS"),
]

USA_FALLBACK = [
    ("Apple Inc.", "AAPL", "AAPL"),
    ("Microsoft Corporation", "MSFT", "MSFT"),
    ("Alphabet Inc. Class A", "GOOGL", "GOOGL"),
    ("Alphabet Inc. Class C", "GOOG", "GOOG"),
    ("Amazon.com, Inc.", "AMZN", "AMZN"),
    ("NVIDIA Corporation", "NVDA", "NVDA"),
    ("Meta Platforms, Inc.", "META", "META"),
    ("Tesla, Inc.", "TSLA", "TSLA"),
    ("Berkshire Hathaway Inc. Class B", "BRK-B", "BRK-B"),
    ("JPMorgan Chase & Co.", "JPM", "JPM"),
    ("Visa Inc.", "V", "V"),
    ("Walmart Inc.", "WMT", "WMT"),
    ("Eli Lilly and Company", "LLY", "LLY"),
    ("Broadcom Inc.", "AVGO", "AVGO"),
    ("Oracle Corporation", "ORCL", "ORCL"),
    ("Mastercard Incorporated", "MA", "MA"),
    ("Exxon Mobil Corporation", "XOM", "XOM"),
    ("Costco Wholesale Corporation", "COST", "COST"),
    ("Netflix, Inc.", "NFLX", "NFLX"),
    ("Johnson & Johnson", "JNJ", "JNJ"),
    ("The Procter & Gamble Company", "PG", "PG"),
    ("The Home Depot, Inc.", "HD", "HD"),
    ("AbbVie Inc.", "ABBV", "ABBV"),
    ("Bank of America Corporation", "BAC", "BAC"),
    ("The Coca-Cola Company", "KO", "KO"),
    ("Salesforce, Inc.", "CRM", "CRM"),
    ("Chevron Corporation", "CVX", "CVX"),
    ("Advanced Micro Devices, Inc.", "AMD", "AMD"),
    ("Merck & Co., Inc.", "MRK", "MRK"),
    ("PepsiCo, Inc.", "PEP", "PEP"),
    ("Adobe Inc.", "ADBE", "ADBE"),
    ("Cisco Systems, Inc.", "CSCO", "CSCO"),
    ("Accenture plc", "ACN", "ACN"),
    ("McDonald's Corporation", "MCD", "MCD"),
    ("Thermo Fisher Scientific Inc.", "TMO", "TMO"),
    ("Linde plc", "LIN", "LIN"),
    ("International Business Machines Corporation", "IBM", "IBM"),
    ("QUALCOMM Incorporated", "QCOM", "QCOM"),
    ("Intuit Inc.", "INTU", "INTU"),
    ("The Walt Disney Company", "DIS", "DIS"),
]


def _fallback_companies(market):
    rows = INDIA_FALLBACK if market.lower() in ["india", "indian"] else USA_FALLBACK
    return pd.DataFrame(rows, columns=["Company", "Symbol", "YahooTicker"])


def _load_companies(filename, market):
    path = DATA_FOLDER / filename
    if path.exists():
        df = pd.read_csv(path)
        required = {"Company", "Symbol", "YahooTicker"}
        if required.issubset(df.columns) and not df.empty:
            return df
    return _fallback_companies(market)


def load_indian_companies():
    return _load_companies("india_stocks.csv", "India")


def load_us_companies():
    return _load_companies("usa_stocks.csv", "USA")


def get_company_options(market):
    companies = load_indian_companies() if market.lower() in ["india", "indian"] else load_us_companies()
    return companies["Company"].dropna().tolist()


def get_ticker(company_name, market=None):
    if market:
        companies = load_indian_companies() if market.lower() in ["india", "indian"] else load_us_companies()
        match = companies[companies["Company"] == company_name]
    else:
        match = pd.concat([load_indian_companies(), load_us_companies()], ignore_index=True)
        match = match[match["Company"] == company_name]
    if match.empty:
        raise ValueError(f"Company not found: {company_name}")
    return str(match.iloc[0]["YahooTicker"])


def get_stock_data(company_name, period="1y", market=None):
    ticker = get_ticker(company_name, market)
    data = yf.Ticker(ticker).history(period=period)
    if data.empty:
        raise ValueError(f"No historical data available for {company_name} ({ticker}).")
    required = ["Open", "High", "Low", "Close", "Volume"]
    missing = [column for column in required if column not in data.columns]
    if missing:
        raise ValueError(f"Downloaded stock data is missing columns: {missing}")
    return data[required].dropna()
