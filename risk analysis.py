
import numpy as np
import pandas as pd


def analyze_risk(stock_data, risk_free_rate=0.0):

    if stock_data is None or stock_data.empty:
        raise ValueError("Stock data is empty.")

    if "Close" not in stock_data.columns:
        raise ValueError("Close price column is missing.")

    prices = pd.to_numeric(
        stock_data["Close"],
        errors="coerce"
    ).dropna()

    prices = prices[prices > 0]

    if len(prices) < 30:
        raise ValueError(
            "At least 30 valid closing prices are required."
        )

    # 1. DAILY RETURNS
    returns = prices.pct_change().dropna()

    if len(returns) < 20:
        raise ValueError(
            "Not enough valid daily returns for risk analysis."
        )

    trading_days = 252

    # 2. ANNUALIZED VOLATILITY
    daily_volatility = returns.std(ddof=1)

    annualized_volatility = (
        daily_volatility * np.sqrt(trading_days) * 100
    )

    # 3. MAXIMUM DRAWDOWN
    running_max = prices.cummax()

    drawdown = (
        prices / running_max
    ) - 1

    maximum_drawdown = drawdown.min() * 100

    # 4. VALUE AT RISK (95%)
    var_threshold = returns.quantile(0.05)

    daily_var = -var_threshold * 100

    # 5. CONDITIONAL VALUE AT RISK (95%)
    tail_returns = returns[
        returns <= var_threshold
    ]

    daily_cvar = (
        -tail_returns.mean() * 100
        if len(tail_returns) > 0
        else 0.0
    )

    # 6. DOWNSIDE DEVIATION
    downside_returns = np.minimum(
        returns.to_numpy(),
        0
    )

    downside_deviation_daily = np.sqrt(
        np.mean(downside_returns ** 2)
    )

    annualized_downside_deviation = (
        downside_deviation_daily
        * np.sqrt(trading_days)
        * 100
    )

    # 7. ANNUALIZED RETURN
    number_of_days = len(returns)

    annualized_return = (
        (prices.iloc[-1] / prices.iloc[0])
        ** (trading_days / number_of_days)
        - 1
    )

    annualized_return_pct = annualized_return * 100

    # 8. SHARPE RATIO
    daily_risk_free_rate = (
        (1 + risk_free_rate) ** (1 / trading_days) - 1
    )

    excess_returns = returns - daily_risk_free_rate

    annualized_excess_return = (
        excess_returns.mean() * trading_days
    )

    if annualized_volatility > 0:
        sharpe_ratio = (
            annualized_excess_return
            / (annualized_volatility / 100)
        )
    else:
        sharpe_ratio = 0.0

    # 9. SORTINO RATIO
    if annualized_downside_deviation > 0:

        sortino_ratio = (
            annualized_excess_return
            / (annualized_downside_deviation / 100)
        )

    else:
        sortino_ratio = 0.0

    # 10. CALMAR RATIO
    if abs(maximum_drawdown) > 0:

        calmar_ratio = (
            annualized_return
            / abs(maximum_drawdown / 100)
        )

    else:
        calmar_ratio = 0.0

    # RISK CLASSIFICATION
    # These are educational thresholds, not universal standards.

    if (
        annualized_volatility >= 30
        or abs(maximum_drawdown) >= 40
    ):
        risk_level = "High"

    elif (
        annualized_volatility >= 15
        or abs(maximum_drawdown) >= 20
    ):
        risk_level = "Moderate"

    else:
        risk_level = "Low"

    explanation = (
        f"Historical risk classification: {risk_level}. "
        f"Annualized volatility is "
        f"{annualized_volatility:.2f}% and maximum drawdown is "
        f"{maximum_drawdown:.2f}%. "
        "Classification uses simplified educational thresholds."
    )

    # RETURN ALL METRICS
    return {

        "Risk Level": risk_level,

        "Annualized Volatility (%)":
            float(annualized_volatility),

        "Maximum Drawdown (%)":
            float(maximum_drawdown),

        "Estimated Daily VaR 95 (%)":
            float(daily_var),

        "Conditional VaR 95 (%)":
            float(daily_cvar),

        "Downside Deviation (%)":
            float(annualized_downside_deviation),

        "Sharpe Ratio":
            float(sharpe_ratio),

        "Sortino Ratio":
            float(sortino_ratio),

        "Calmar Ratio":
            float(calmar_ratio),

        "Annualized Return (%)":
            float(annualized_return_pct),

        "Explanation": explanation
    }
