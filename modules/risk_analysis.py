import numpy as np
import pandas as pd


def analyze_risk(stock_data, risk_free_rate=0.0):
    if stock_data is None or stock_data.empty:
        raise ValueError("Stock data is empty.")
    if "Close" not in stock_data.columns:
        raise ValueError("Close price column is missing.")
    prices = pd.to_numeric(stock_data["Close"], errors="coerce").dropna()
    prices = prices[prices > 0]
    if len(prices) < 30:
        raise ValueError("At least 30 valid closing prices are required.")
    returns = prices.pct_change().dropna()
    if len(returns) < 20:
        raise ValueError("Not enough valid daily returns for risk analysis.")
    trading_days = 252
    annualized_volatility = returns.std(ddof=1) * np.sqrt(trading_days) * 100
    maximum_drawdown = ((prices / prices.cummax()) - 1).min() * 100
    var_threshold = returns.quantile(0.05)
    daily_var = -var_threshold * 100
    tail = returns[returns <= var_threshold]
    daily_cvar = -tail.mean() * 100 if len(tail) else 0.0
    downside = np.minimum(returns.to_numpy(), 0)
    downside_deviation = np.sqrt(np.mean(downside ** 2)) * np.sqrt(trading_days) * 100
    n = len(returns)
    annualized_return = (prices.iloc[-1] / prices.iloc[0]) ** (trading_days / n) - 1
    annualized_return_pct = annualized_return * 100
    daily_rf = (1 + risk_free_rate) ** (1 / trading_days) - 1
    annualized_excess = (returns - daily_rf).mean() * trading_days
    sharpe = annualized_excess / (annualized_volatility / 100) if annualized_volatility > 0 else 0.0
    sortino = annualized_excess / (downside_deviation / 100) if downside_deviation > 0 else 0.0
    calmar = annualized_return / abs(maximum_drawdown / 100) if abs(maximum_drawdown) > 0 else 0.0
    if annualized_volatility >= 30 or abs(maximum_drawdown) >= 40:
        level = "High"
    elif annualized_volatility >= 15 or abs(maximum_drawdown) >= 20:
        level = "Moderate"
    else:
        level = "Low"
    explanation = f"Historical risk classification: {level}. Annualized volatility is {annualized_volatility:.2f}% and maximum drawdown is {maximum_drawdown:.2f}%. Classification uses simplified educational thresholds."
    return {"Risk Level": level, "Annualized Volatility (%)": float(annualized_volatility), "Maximum Drawdown (%)": float(maximum_drawdown), "Estimated Daily VaR 95 (%)": float(daily_var), "Conditional VaR 95 (%)": float(daily_cvar), "Downside Deviation (%)": float(downside_deviation), "Sharpe Ratio": float(sharpe), "Sortino Ratio": float(sortino), "Calmar Ratio": float(calmar), "Annualized Return (%)": float(annualized_return_pct), "Explanation": explanation}
