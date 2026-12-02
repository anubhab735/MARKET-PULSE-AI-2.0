
import pandas as pd


def format_value(value, decimals=2):
    """Format numerical values safely."""
    try:
        if pd.isna(value):
            return "Unavailable"
        if isinstance(value, (int, float)):
            return f"{value:.{decimals}f}"
    except (TypeError, ValueError):
        pass

    return str(value)


def add_table_to_report(report, title, data, max_rows=20):
    """Add a DataFrame or dictionary to the report."""

    report.append(f"\n{title}")
    report.append("-" * 55)

    if data is None:
        report.append("Data not supplied.")
        return

    if isinstance(data, pd.DataFrame):
        if data.empty:
            report.append("No data available.")
            return

        report.append(data.head(max_rows).to_string(index=False))

    elif isinstance(data, dict):
        if not data:
            report.append("No data available.")
            return

        for key, value in data.items():
            if isinstance(value, (dict, list, tuple)):
                report.append(f"{key}: {str(value)}")
            else:
                report.append(f"{key}: {format_value(value)}")

    elif isinstance(data, (list, tuple)):
        if not data:
            report.append("No data available.")
            return

        for item in data[:max_rows]:
            report.append(str(item))

    else:
        report.append(str(data))


def generate_research_report(
    company_name,
    historical_data,
    news_data,
    sentiment_summary,
    risk_data,
    model_comparison=None,
    cross_validation=None,
    emotion_summary=None,
    emotion_data=None,
    candlestick_patterns=None,
    pattern_summary=None
):
    """
    Generates an educational company research report
    using historical data, model evaluation, news,
    emotion analysis, risk metrics and candlestick patterns.

    Optional inputs must be passed by app.py.
    """

    report = []

    report.append("=" * 65)
    report.append(f"MARKETPULSE AI - COMPANY RESEARCH REPORT")
    report.append(f"Company: {company_name}")
    report.append("=" * 65)

    # 1. Historical stock performance
    report.append("\n1. HISTORICAL STOCK PERFORMANCE")
    report.append("-" * 55)

    if (
        historical_data is not None
        and not historical_data.empty
        and "Close" in historical_data.columns
    ):
        closing_prices = pd.to_numeric(
            historical_data["Close"], errors="coerce"
        ).dropna()

        if len(closing_prices) >= 2:
            latest_price = float(closing_prices.iloc[-1])
            first_price = float(closing_prices.iloc[0])

            change = latest_price - first_price

            percentage_change = (
                (change / first_price) * 100
                if first_price != 0 else 0
            )

            report.append(
                f"Latest closing price: {latest_price:.2f}"
            )
            report.append(
                f"First available closing price: {first_price:.2f}"
            )
            report.append(
                f"Historical price change: {change:.2f}"
            )
            report.append(
                f"Historical percentage change: {percentage_change:.2f}%"
            )
            report.append(
                f"Period high: {closing_prices.max():.2f}"
            )
            report.append(
                f"Period low: {closing_prices.min():.2f}"
            )
            report.append(
                f"Average closing price: {closing_prices.mean():.2f}"
            )
        else:
            report.append("Not enough historical data available.")
    else:
        report.append("Historical stock data unavailable.")

    # 2. Four algorithm comparison
    add_table_to_report(
        report,
        "2. FOUR-ALGORITHM PERFORMANCE COMPARISON",
        model_comparison
    )

    report.append(
        "\nAlgorithms included in the project: "
        "Random Forest, Linear Regression, XGBoost and DNN."
    )

    report.append(
        "Model performance should be evaluated using "
        "MAE, MSE, RMSE, MAPE and R-squared (R²), "
        "where available."
    )

    # 3. Five-fold cross-validation
    report.append("\n3. FIVE-FOLD TIME-SERIES CROSS-VALIDATION")
    report.append("-" * 55)

    if isinstance(cross_validation, dict):
        add_table_to_report(
            report,
            "Cross-validation summary",
            cross_validation.get("summary")
        )

        add_table_to_report(
            report,
            "Individual fold results",
            cross_validation.get("fold_results")
        )

        best_model = cross_validation.get("best_model")

        if best_model:
            report.append(
                f"\nBest model according to cross-validation: {best_model}"
            )
    else:
        report.append(
            "Cross-validation results were not supplied."
        )

    # 4. Historical risk analysis
    report.append("\n4. HISTORICAL RISK ANALYSIS")
    report.append("-" * 55)

    if isinstance(risk_data, dict):
        risk_parameters = [
            "Annualized Volatility (%)",
            "Maximum Drawdown (%)",
            "Estimated Daily VaR 95 (%)",
            "Conditional VaR 95 (%)",
            "Downside Deviation (%)",
            "Sharpe Ratio",
            "Sortino Ratio",
            "Calmar Ratio"
        ]

        report.append(
            f"Risk Level: {risk_data.get('Risk Level', 'Unavailable')}"
        )

        for parameter in risk_parameters:
            value = risk_data.get(parameter, "Unavailable")
            report.append(f"{parameter}: {format_value(value)}")

        report.append(
            "\nRisk explanation: "
            + str(risk_data.get(
                "Explanation",
                "No risk explanation available."
            ))
        )
    else:
        report.append("Historical risk information unavailable.")

    # 5. News sentiment
    report.append("\n5. NEWS SENTIMENT ANALYSIS")
    report.append("-" * 55)

    if sentiment_summary is not None:
        report.append(str(sentiment_summary))
    else:
        report.append("News sentiment unavailable.")

    # 6. Recent news
    report.append("\n6. RECENT COMPANY NEWS")
    report.append("-" * 55)

    if news_data is not None and not news_data.empty:
        for _, row in news_data.head(10).iterrows():
            headline = row.get(
                "Headline",
                row.get("title", "Headline unavailable")
            )

            sentiment = row.get(
                "Sentiment",
                "Not classified"
            )

            report.append(
                f"- {headline} (Sentiment: {sentiment})"
            )
    else:
        report.append("No recent news available.")

    # 7. Emotion analysis
    report.append("\n7. NEWS EMOTION ANALYSIS")
    report.append("-" * 55)

    if emotion_summary is not None:
        report.append(str(emotion_summary))
    else:
        report.append("Emotion summary was not supplied.")

    if emotion_data is not None:
        add_table_to_report(
            report,
            "Emotion analysis details",
            emotion_data
        )

    # 8. Candlestick pattern analysis
    report.append("\n8. CANDLESTICK PATTERN ANALYSIS")
    report.append("-" * 55)

    if pattern_summary is not None:
        report.append(str(pattern_summary))
    else:
        report.append("Pattern summary was not supplied.")

    if candlestick_patterns is not None:
        add_table_to_report(
            report,
            "Detected candlestick patterns",
            candlestick_patterns
        )

    # 9. Overall research summary
    report.append("\n9. OVERALL RESEARCH SUMMARY")
    report.append("-" * 55)

    report.append(
        "This report combines historical stock performance, "
        "machine-learning model evaluation, cross-validation, "
        "historical risk measurements, news sentiment, "
        "emotion analysis and candlestick pattern information."
    )

    report.append(
        "The findings depend on the quality and availability "
        "of the data supplied to the research assistant."
    )

    report.append(
        "Model evaluation results describe performance on "
        "historical test data and do not guarantee future accuracy."
    )

    # 10. Disclaimer
    report.append("\n10. EDUCATIONAL DISCLAIMER")
    report.append("-" * 55)

    report.append(
        "This report is intended for educational and research "
        "purposes only. Historical data, model predictions, "
        "sentiment scores, emotions and technical patterns "
        "cannot reliably predict future market movements. "
        "This report is not a recommendation to buy or sell "
        "any financial instrument."
    )

    report.append("\n" + "=" * 65)
    report.append("END OF MARKETPULSE AI RESEARCH REPORT")
    report.append("=" * 65)

    return "\n".join(report)
