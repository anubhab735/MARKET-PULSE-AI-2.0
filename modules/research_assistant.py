import pandas as pd


def format_value(value, decimals=2):
    try:
        if pd.isna(value):
            return "Unavailable"
        if isinstance(value, (int, float)):
            return f"{value:.{decimals}f}"
    except (TypeError, ValueError):
        pass
    return str(value)


def add_table_to_report(report, title, data, max_rows=20):
    report.append(f"\n{title}")
    report.append("-" * 55)
    if data is None:
        report.append("Data not supplied.")
    elif isinstance(data, pd.DataFrame):
        report.append("No data available." if data.empty else data.head(max_rows).to_string(index=False))
    elif isinstance(data, dict):
        if not data:
            report.append("No data available.")
        else:
            for key, value in data.items():
                report.append(f"{key}: {format_value(value)}")
    elif isinstance(data, (list, tuple)):
        report.extend(str(item) for item in data[:max_rows])
    else:
        report.append(str(data))


def generate_research_report(company_name, historical_data, news_data, sentiment_summary, risk_data, model_comparison=None, cross_validation=None, emotion_summary=None, emotion_data=None, candlestick_patterns=None, pattern_summary=None):
    report = ["=" * 65, "MARKETPULSE AI - COMPANY RESEARCH REPORT", f"Company: {company_name}", "=" * 65]
    report.append("\n1. HISTORICAL STOCK PERFORMANCE")
    if historical_data is not None and not historical_data.empty and "Close" in historical_data.columns:
        prices = pd.to_numeric(historical_data["Close"], errors="coerce").dropna()
        if len(prices) >= 2:
            first, latest = float(prices.iloc[0]), float(prices.iloc[-1])
            change = latest - first
            pct = change / first * 100 if first else 0
            report.extend([f"Latest closing price: {latest:.2f}", f"First available closing price: {first:.2f}", f"Historical price change: {change:.2f}", f"Historical percentage change: {pct:.2f}%", f"Period high: {prices.max():.2f}", f"Period low: {prices.min():.2f}", f"Average closing price: {prices.mean():.2f}"])
    else:
        report.append("Historical stock data unavailable.")
    add_table_to_report(report, "2. FOUR-ALGORITHM PERFORMANCE COMPARISON", model_comparison)
    report.append("Algorithms included: Random Forest, Linear Regression, XGBoost and DNN.")
    report.append("\n3. TIME-SERIES CROSS-VALIDATION")
    if isinstance(cross_validation, dict):
        add_table_to_report(report, "Cross-validation summary", cross_validation.get("summary"))
        add_table_to_report(report, "Individual fold results", cross_validation.get("fold_results"))
        if cross_validation.get("best_model"):
            report.append(f"Best model according to cross-validation: {cross_validation['best_model']}")
    else:
        report.append("Cross-validation results were not supplied.")
    add_table_to_report(report, "4. HISTORICAL RISK ANALYSIS", risk_data)
    add_table_to_report(report, "5. NEWS SENTIMENT SUMMARY", sentiment_summary)
    add_table_to_report(report, "6. RECENT COMPANY NEWS", news_data)
    add_table_to_report(report, "7. NEWS EMOTION SUMMARY", emotion_summary)
    add_table_to_report(report, "8. EMOTION DETAILS", emotion_data)
    add_table_to_report(report, "9. CANDLESTICK PATTERNS", pattern_summary)
    add_table_to_report(report, "Detected candlestick pattern details", candlestick_patterns)
    report.extend(["\n10. EDUCATIONAL DISCLAIMER", "Historical observations and model scores do not guarantee future performance. This report is for education only, not a recommendation to buy or sell.", "=" * 65])
    return "\n".join(report)
