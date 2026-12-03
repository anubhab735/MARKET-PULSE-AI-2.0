
import streamlit as st
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go

from modules.stock_data import get_stock_data, get_company_options
from modules.prediction import predict_stock_price
from modules.train_models import train_and_compare_models
from modules.news_analysis import get_stock_news, get_sentiment_summary
from modules.emotion_analysis import analyze_emotions, get_emotion_summary
from modules.risk_analysis import analyze_risk
from modules.research_assistant import generate_research_report
from modules.mutual_funds import search_mutual_funds, load_mutual_fund_nav
from modules.mutual_fund_models import compare_mutual_funds
from modules.candlestick_analysis import (
    detect_candlestick_patterns,
    get_pattern_summary
)


# ==========================================================
# PAGE CONFIGURATION
# ==========================================================

st.set_page_config(
    page_title="MarketPulse AI",
    page_icon="📈",
    layout="wide"
)

st.title("📈 MarketPulse AI")
st.subheader("AI-Powered Stock Market Research Dashboard")

st.info(
    "Educational project. Predictions and analysis are experimental "
    "and are not financial advice."
)


# ==========================================================
# SESSION STATE
# ==========================================================

session_defaults = {
    "model_comparison": None,
    "cross_validation": None,
    "model_predictions": None,
    "news_data": None,
    "sentiment_summary": None,
    "emotion_data": None,
    "emotion_summary": None,
    "risk_data": None,
    "risk_rate": 0.0,
    "prediction_data": None
}

for key, value in session_defaults.items():
    if key not in st.session_state:
        st.session_state[key] = value

# Keep mutual fund selections independent from the stock dashboard filters.
if "mf_search_results" not in st.session_state:
    st.session_state["mf_search_results"] = None
if "mf_selected_funds" not in st.session_state:
    st.session_state["mf_selected_funds"] = []
if "mf_comparison_result" not in st.session_state:
    st.session_state["mf_comparison_result"] = None



# ==========================================================
# MUTUAL FUND SEARCH AND FIVE-FUND SELECTION
# ==========================================================

st.divider()
st.header("🔎 Mutual Fund Search & Selection")
st.write(
    "Search Indian mutual fund schemes, select up to five funds, "
    "and compare five machine-learning models on historical NAV data."
)
st.caption(
    "Fund scheme names and codes are retrieved from MFapi.in. "
    "This is an educational research feature, not an investment recommendation."
)

with st.form("mutual_fund_search_form"):
    mf_query = st.text_input(
        "Search by fund name or fund house",
        placeholder="Example: HDFC, SBI, ICICI Prudential, Nifty 50"
    )
    mf_search_submitted = st.form_submit_button("Search Mutual Funds")

if mf_search_submitted:
    if len(mf_query.strip()) < 2:
        st.warning("Please enter at least two characters to search.")
    else:
        try:
            with st.spinner("Searching mutual fund schemes..."):
                st.session_state["mf_search_results"] = search_mutual_funds(
                    mf_query.strip()
                )
            if st.session_state["mf_search_results"].empty:
                st.info("No matching schemes found. Try another search.")
            else:
                st.success(
                    f"Found {len(st.session_state['mf_search_results'])} matching schemes."
                )
        except Exception as mf_error:
            st.error(f"Mutual fund search failed: {mf_error}")

mf_results = st.session_state.get("mf_search_results")

if mf_results is not None and not mf_results.empty:
    st.subheader("Search Results")
    st.dataframe(
        mf_results.rename(
            columns={
                "schemeCode": "Scheme Code",
                "schemeName": "Scheme Name"
            }
        ),
        use_container_width=True,
        hide_index=True
    )

    mf_options = {
        f"{row['schemeName']} (Code: {row['schemeCode']})": {
            "scheme_code": str(row["schemeCode"]),
            "scheme_name": str(row["schemeName"])
        }
        for _, row in mf_results.iterrows()
    }
    selected_label = st.selectbox(
        "Choose a fund to add",
        options=list(mf_options.keys()),
        key="mf_fund_to_add"
    )

    if st.button("➕ Add Fund to Comparison", key="add_mf_fund"):
        chosen_fund = mf_options[selected_label]
        current_funds = st.session_state["mf_selected_funds"]
        existing_codes = {fund["scheme_code"] for fund in current_funds}

        if chosen_fund["scheme_code"] in existing_codes:
            st.warning("This fund is already in your comparison list.")
        elif len(current_funds) >= 5:
            st.warning("You can select a maximum of five mutual funds.")
        else:
            current_funds.append(chosen_fund)
            st.session_state["mf_selected_funds"] = current_funds
            st.success(f"Added: {chosen_fund['scheme_name']}")
            st.rerun()

st.subheader("Your Five-Fund Comparison List")
selected_funds = st.session_state["mf_selected_funds"]

if selected_funds:
    selected_table = pd.DataFrame([
        {
            "No.": index + 1,
            "Fund Name": fund["scheme_name"],
            "Scheme Code": fund["scheme_code"]
        }
        for index, fund in enumerate(selected_funds)
    ])
    st.dataframe(selected_table, use_container_width=True, hide_index=True)

    remove_labels = {
        f"{fund['scheme_name']} (Code: {fund['scheme_code']})": fund["scheme_code"]
        for fund in selected_funds
    }
    fund_to_remove = st.selectbox(
        "Select a fund to remove",
        options=list(remove_labels.keys()),
        key="mf_fund_to_remove"
    )
    if st.button("Remove Selected Fund", key="remove_mf_fund"):
        remove_code = remove_labels[fund_to_remove]
        st.session_state["mf_selected_funds"] = [
            fund for fund in selected_funds
            if fund["scheme_code"] != remove_code
        ]
        st.rerun()
else:
    st.info("No funds selected yet. Search above and add up to five funds.")

st.progress(len(selected_funds) / 5)
st.caption(f"{len(selected_funds)} of 5 funds selected.")

if len(selected_funds) == 5:
    st.success("Five funds selected and ready for model evaluation.")

if selected_funds:
    st.caption(
        "The model comparison is a historical experiment. Directional "
        "classification metrics are not a guarantee of future performance."
    )
    if st.button("Run Five-Model Mutual Fund Comparison", key="run_mf_models"):
        try:
            prepared_funds = []
            progress = st.progress(0)
            status = st.empty()
            for fund_index, fund in enumerate(selected_funds, start=1):
                status.write(
                    f"Loading NAV history for {fund['scheme_name']} "
                    f"({fund_index}/{len(selected_funds)})..."
                )
                nav_history = load_mutual_fund_nav(fund["scheme_code"])
                prepared_funds.append({
                    **fund,
                    "nav_data": nav_history,
                })
                progress.progress(fund_index / len(selected_funds))

            status.write("Training and evaluating five models for each fund...")
            st.session_state["mf_comparison_result"] = compare_mutual_funds(
                prepared_funds
            )
            status.empty()
            progress.empty()
            st.success("Mutual fund model comparison completed.")
        except Exception as mf_model_error:
            st.session_state["mf_comparison_result"] = None
            st.error(f"Mutual fund comparison failed: {mf_model_error}")

mf_results_comparison = st.session_state.get("mf_comparison_result")
if mf_results_comparison:
    st.divider()
    st.header("📊 Mutual Fund Five-Model Evaluation")
    all_prediction_frames = []

    for fund_result in mf_results_comparison:
        st.subheader(fund_result["scheme_name"])
        st.caption(
            f"Scheme code: {fund_result['scheme_code']} | "
            f"NAV observations: {fund_result['observations']} | "
            f"Training rows: {fund_result['training_observations']} | "
            f"Test rows: {fund_result['testing_observations']}"
        )
        st.dataframe(
            fund_result["metrics"].round(4),
            use_container_width=True,
            hide_index=True,
        )
        all_prediction_frames.append(fund_result["predictions"])

        roc_curves = fund_result["roc_curves"]
        if roc_curves:
            roc_rows = []
            for model_name, curve in roc_curves.items():
                roc_rows.extend([
                    {
                        "False Positive Rate": x,
                        "True Positive Rate": y,
                        "Model": f"{model_name} (AUC {curve['AUC']:.3f})",
                    }
                    for x, y in zip(curve["FPR"], curve["TPR"])
                ])
            st.plotly_chart(
                px.line(
                    pd.DataFrame(roc_rows),
                    x="False Positive Rate",
                    y="True Positive Rate",
                    color="Model",
                    title=f"Directional ROC Curves — {fund_result['scheme_name']}",
                ),
                use_container_width=True,
            )
        else:
            st.info(
                "ROC-AUC is unavailable for this fund's test window because "
                "the actual direction contains only one class (all up or all down)."
            )

        pr_curves = fund_result["pr_curves"]
        if pr_curves:
            pr_rows = []
            for model_name, curve in pr_curves.items():
                pr_rows.extend([
                    {
                        "Recall": x,
                        "Precision": y,
                        "Model": f"{model_name} (AP {curve['AUC']:.3f})",
                    }
                    for x, y in zip(curve["Recall"], curve["Precision"])
                ])
            st.plotly_chart(
                px.line(
                    pd.DataFrame(pr_rows),
                    x="Recall",
                    y="Precision",
                    color="Model",
                    title=f"Precision–Recall Curves — {fund_result['scheme_name']}",
                ),
                use_container_width=True,
            )
        else:
            st.info(
                "Precision–Recall AUC is unavailable because the test window "
                "does not contain both upward and downward observations."
            )

    if all_prediction_frames:
        combined_predictions = pd.concat(all_prediction_frames, ignore_index=True)
        st.divider()
        st.subheader("NAV Prediction Error Boxplot")
        st.write(
            "Each box shows the distribution of signed test-set NAV errors "
            "(actual NAV minus predicted NAV) for one model and fund."
        )
        boxplot_fig = px.box(
            combined_predictions,
            x="Model",
            y="Prediction Error",
            color="Fund",
            points="outliers",
            title="NAV Prediction Error Distribution by Model and Fund",
        )
        st.plotly_chart(boxplot_fig, use_container_width=True)

        st.subheader("Actual vs Predicted NAV")
        chosen_fund_name = st.selectbox(
            "Choose a fund to inspect",
            options=[item["scheme_name"] for item in mf_results_comparison],
            key="mf_prediction_fund_view",
        )
        chosen_predictions = combined_predictions[
            combined_predictions["Fund"] == chosen_fund_name
        ]
        chosen_long = chosen_predictions.melt(
            id_vars=["Date", "Model"],
            value_vars=["Actual NAV", "Predicted NAV"],
            var_name="Series",
            value_name="NAV",
        )
        nav_chart = px.line(
            chosen_long,
            x="Date",
            y="NAV",
            color="Model",
            line_dash="Series",
            title=f"Actual vs Predicted NAV — {chosen_fund_name}",
        )
        st.plotly_chart(nav_chart, use_container_width=True)

        st.download_button(
            "Download All Mutual Fund Model Results",
            data=combined_predictions.to_csv(index=False),
            file_name="MarketPulseAI_Mutual_Fund_Predictions.csv",
            mime="text/csv",
            key="download_mf_predictions",
        )


# ==========================================================
# PREPARE MACHINE LEARNING DATASET
# ==========================================================

def prepare_comparison_dataset(stock_data):

    df = stock_data[["Close"]].copy()

    for i in range(1, 6):
        df[f"Lag_{i}"] = df["Close"].shift(i)

    df = df.dropna()

    if len(df) < 60:
        raise ValueError(
            "Not enough historical data. Select a longer period."
        )

    X = df.drop(columns=["Close"])
    y = df["Close"]

    split = int(len(df) * 0.80)

    return {
        "X_train": X.iloc[:split],
        "X_test": X.iloc[split:],
        "y_train": y.iloc[:split],
        "y_test": y.iloc[split:]
    }


# ==========================================================
# SIDEBAR
# ==========================================================

st.sidebar.header("Stock Selection")

market = st.sidebar.selectbox(
    "Select Market",
    ["India", "USA"]
)

companies = get_company_options(market)

if companies is None or len(companies) == 0:
    st.error("No companies available.")
    st.stop()

company_name = st.sidebar.selectbox(
    "Select Company",
    companies
)

period = st.sidebar.selectbox(
    "Select Historical Period",
    ["1mo", "3mo", "6mo", "1y", "2y", "5y"],
    index=3
)


# Reset stored analysis when the selected company or period changes.

selection_key = f"{market}_{company_name}_{period}"

if st.session_state.get("selection_key") != selection_key:

    for key, value in session_defaults.items():
        st.session_state[key] = value

    st.session_state["selection_key"] = selection_key


# ==========================================================
# FETCH HISTORICAL DATA
# ==========================================================

st.header(f"Company: {company_name}")

with st.spinner("Loading historical stock data..."):

    try:

        historical_data = get_stock_data(
            company_name,
            period,
            market
        )

        if historical_data is None or historical_data.empty:
            st.error("Unable to fetch stock data.")
            st.stop()

        historical_data = historical_data.copy()

        required_columns = ["Open", "High", "Low", "Close"]

        missing_columns = [
            col for col in required_columns
            if col not in historical_data.columns
        ]

        if missing_columns:
            st.error(f"Missing columns: {missing_columns}")
            st.stop()

        historical_data["Close"] = pd.to_numeric(
            historical_data["Close"],
            errors="coerce"
        )

        historical_data = historical_data.dropna(
            subset=["Close"]
        )

        if historical_data.empty:
            st.error("No valid closing prices found.")
            st.stop()

        latest_price = float(historical_data["Close"].iloc[-1])
        first_price = float(historical_data["Close"].iloc[0])

        price_change = latest_price - first_price

        percentage_change = (
            price_change / first_price * 100
            if first_price != 0 else 0
        )

        chart_data = historical_data.reset_index()

        if "Date" not in chart_data.columns:
            chart_data = chart_data.rename(
                columns={chart_data.columns[0]: "Date"}
            )

        # ==================================================
        # HISTORICAL OVERVIEW
        # ==================================================

        st.header("📊 Historical Stock Overview")

        col1, col2, col3 = st.columns(3)

        col1.metric("Latest Closing Price", f"{latest_price:.2f}")
        col2.metric("Historical Change", f"{price_change:.2f}")
        col3.metric(
            "Historical Change (%)",
            f"{percentage_change:.2f}%"
        )

        # ==================================================
        # HISTORICAL PRICE CHART
        # ==================================================

        st.subheader("Historical Stock Price Chart")

        price_fig = px.line(
            chart_data,
            x="Date",
            y="Close",
            title=f"{company_name} Historical Price"
        )

        st.plotly_chart(price_fig, use_container_width=True)

        # ==================================================
        # CANDLESTICK ANALYSIS
        # ==================================================

        st.header("🕯️ Candlestick Pattern Analysis")

        candlestick_data = detect_candlestick_patterns(
            chart_data.copy()
        )

        pattern_summary = get_pattern_summary(
            candlestick_data
        )

        candle_fig = go.Figure()

        candle_fig.add_trace(
            go.Candlestick(
                x=candlestick_data["Date"],
                open=candlestick_data["Open"],
                high=candlestick_data["High"],
                low=candlestick_data["Low"],
                close=candlestick_data["Close"],
                name="Stock Price"
            )
        )

        detected_patterns = candlestick_data[
            candlestick_data["Pattern"] != "No Pattern"
        ].copy()

        if not detected_patterns.empty:

            candle_fig.add_trace(
                go.Scatter(
                    x=detected_patterns["Date"],
                    y=detected_patterns["Close"],
                    mode="markers+text",
                    text=detected_patterns["Pattern"],
                    textposition="top center",
                    name="Detected Patterns",
                    marker=dict(size=10, symbol="diamond")
                )
            )

        candle_fig.update_layout(
            title=f"{company_name} Candlestick Chart",
            xaxis_title="Date",
            yaxis_title="Stock Price",
            xaxis_rangeslider_visible=False,
            height=600
        )

        st.plotly_chart(candle_fig, use_container_width=True)

        st.subheader("Detected Patterns")

        if pattern_summary is not None and not pattern_summary.empty:

            st.dataframe(
                pattern_summary,
                use_container_width=True,
                hide_index=True
            )

            st.download_button(
                "Download Candlestick Results",
                data=pattern_summary.to_csv(index=False),
                file_name="candlestick_patterns.csv",
                mime="text/csv"
            )

        else:
            st.info("No recognized patterns detected.")

        # ==================================================
        # RANDOM FOREST PREDICTION
        # ==================================================

        st.header("🤖 AI Stock Price Prediction")

        days = st.slider(
            "Prediction Days",
            min_value=1,
            max_value=30,
            value=7
        )

        if st.button("Generate Prediction"):

            with st.spinner("Generating prediction..."):

                prediction = predict_stock_price(
                    historical_data,
                    days=days
                )

                st.session_state["prediction_data"] = prediction

        if st.session_state["prediction_data"] is not None:

            st.dataframe(
                st.session_state["prediction_data"],
                use_container_width=True
            )

            st.warning(
                "Experimental estimate only. It is not a guaranteed forecast."
            )

        # ==================================================
        # FOUR ALGORITHM COMPARISON
        # ==================================================

        st.header("🧠 Four Algorithm Comparison")

        st.write(
            "Compare Random Forest, Linear Regression, "
            "XGBoost and Deep Neural Network."
        )

        st.subheader("Select Cross-Validation Folds")

        st.write(
            "Choose how many chronological validation folds "
            "should be used to evaluate the four algorithms."
        )

        selected_folds = st.select_slider(
            "Number of Cross-Validation Folds",
            options=[5, 6, 7, 8, 9, 10],
            value=5,
            key="selected_cv_folds"
        )

        st.info(
            f"You selected {selected_folds}-fold Time Series "
            "Cross-Validation."
        )

        if st.button("Run Four Algorithm Comparison"):

            try:

                with st.spinner(
                    f"Training four algorithms and running "
                    f"{selected_folds}-fold cross-validation. "
                    "This may take some time..."
                ):

                    dataset = prepare_comparison_dataset(
                        historical_data
                    )

                    result = train_and_compare_models(
                        dataset,
                        n_splits=selected_folds
                    )

                    st.session_state["model_comparison"] = (
                        result["comparison"]
                    )

                    st.session_state["cross_validation"] = (
                        result["cross_validation"]
                    )

                    st.session_state["model_predictions"] = (
                        result["predictions"]
                    )

                st.success(
                    f"Four algorithm comparison and "
                    f"{selected_folds}-fold validation completed!"
                )

            except Exception as model_error:

                st.error(
                    f"Model comparison failed: {model_error}"
                )

        # ==================================================
        # DISPLAY MODEL COMPARISON
        # ==================================================

        comparison = st.session_state["model_comparison"]

        if comparison is not None:

            st.subheader("🏆 Final Test Set Comparison")

            st.dataframe(
                comparison,
                use_container_width=True,
                hide_index=True
            )

            if "MAE" in comparison.columns:

                mae_fig = px.bar(
                    comparison,
                    x="Algorithm",
                    y="MAE",
                    title="Model Comparison - MAE (Lower is Better)",
                    text="MAE"
                )

                st.plotly_chart(
                    mae_fig,
                    use_container_width=True
                )

            prediction_data = (
                st.session_state["model_predictions"].copy()
            )

            prediction_data.index.name = "Date"
            prediction_data = prediction_data.reset_index()

            prediction_columns = [
                "Random Forest",
                "Linear Regression",
                "XGBoost",
                "DNN"
            ]

            available_columns = [
                col for col in prediction_columns
                if col in prediction_data.columns
            ]

            if available_columns:

                prediction_long = prediction_data.melt(
                    id_vars=["Date", "Actual"],
                    value_vars=available_columns,
                    var_name="Algorithm",
                    value_name="Predicted Price"
                )

                prediction_fig = px.line(
                    prediction_long,
                    x="Date",
                    y="Predicted Price",
                    color="Algorithm",
                    title="Four Algorithm Predictions"
                )

                st.plotly_chart(
                    prediction_fig,
                    use_container_width=True
                )

            st.download_button(
                "Download Model Comparison",
                data=comparison.to_csv(index=False),
                file_name="model_comparison.csv",
                mime="text/csv"
            )

        # ==================================================
        # DYNAMIC TIME SERIES CROSS-VALIDATION
        # ==================================================

        cv_result = st.session_state["cross_validation"]

        if cv_result is not None:

            st.divider()

            actual_folds = cv_result.get(
                "n_splits",
                selected_folds
            )

            st.header(
                f"🔬 {actual_folds}-Fold Time Series Cross-Validation"
            )

            st.write(
                f"The four algorithms were evaluated using "
                f"{actual_folds} chronological validation folds."
            )

            st.success(
                f"Best Cross-Validated Algorithm: "
                f"{cv_result['best_model']}"
            )

            cv_summary = cv_result["summary"]
            fold_results = cv_result["fold_results"]

            st.subheader("Average Cross-Validation Performance")

            st.dataframe(
                cv_summary,
                use_container_width=True,
                hide_index=True
            )

            st.subheader("Individual Fold Results")

            st.dataframe(
                fold_results,
                use_container_width=True,
                hide_index=True
            )

            if "MAE MEAN" in cv_summary.columns:

                cv_fig = px.bar(
                    cv_summary,
                    x="Algorithm",
                    y="MAE MEAN",
                    title=f"Average MAE Across {actual_folds} Folds",
                    text="MAE MEAN"
                )

                st.plotly_chart(
                    cv_fig,
                    use_container_width=True
                )

            if "RMSE MEAN" in cv_summary.columns:

                rmse_fig = px.bar(
                    cv_summary,
                    x="Algorithm",
                    y="RMSE MEAN",
                    title=f"Average RMSE Across {actual_folds} Folds",
                    text="RMSE MEAN"
                )

                st.plotly_chart(
                    rmse_fig,
                    use_container_width=True
                )

            with st.expander("Understand Cross-Validation"):

                st.markdown(
                    """
                    **What is Time Series Cross-Validation?**

                    Time Series Cross-Validation evaluates a model
                    across multiple chronological validation periods.

                    - Earlier observations are used for training.
                    - Later observations are used for validation.
                    - The training window expands across folds.
                    - Future observations are never randomly mixed
                      into the past training data.

                    This approach is appropriate for chronological
                    financial time-series evaluation.
                    """
                )

                st.markdown("**Mean Absolute Error (MAE)**")

                st.latex(
                    r"MAE=\frac{1}{n}\sum_{i=1}^{n}"
                    r"|y_i-\hat{y}_i|"
                )

                st.markdown("**Root Mean Squared Error (RMSE)**")

                st.latex(
                    r"RMSE=\sqrt{\frac{1}{n}\sum_{i=1}^{n}"
                    r"(y_i-\hat{y}_i)^2}"
                )

                st.markdown("**Mean Cross-Validation Error**")

                st.latex(
                    r"\overline{MAE}="
                    r"\frac{1}{K}\sum_{k=1}^{K}MAE_k"
                )

                st.write(
                    "Here, K is the selected number of folds, "
                    "y is the actual value and ŷ is the predicted value."
                )

            st.download_button(
                f"Download {actual_folds}-Fold Results",
                data=fold_results.to_csv(index=False),
                file_name=(
                    f"MarketPulseAI_{actual_folds}Fold_Results.csv"
                ),
                mime="text/csv"
            )

            st.download_button(
                "Download Cross-Validation Summary",
                data=cv_summary.to_csv(index=False),
                file_name=(
                    f"MarketPulseAI_{actual_folds}Fold_Summary.csv"
                ),
                mime="text/csv"
            )

        # ==================================================
        # HISTORICAL DATA
        # ==================================================

        with st.expander("View Historical Stock Data"):

            st.dataframe(
                historical_data.tail(30),
                use_container_width=True
            )

        # ==================================================
        # NEWS ANALYSIS
        # ==================================================

        st.header("📰 Company News Analysis")

        if st.button("Fetch Latest News"):

            with st.spinner("Fetching company news..."):

                news_data = get_stock_news(
                    company_name,
                    market=market,
                    limit=15
                )

                if news_data is None:
                    news_data = pd.DataFrame()

                st.session_state["news_data"] = news_data

                if not news_data.empty:

                    st.session_state["sentiment_summary"] = (
                        get_sentiment_summary(news_data)
                    )

                else:

                    st.session_state["sentiment_summary"] = (
                        "No news sentiment available."
                    )

        news_data = st.session_state["news_data"]

        if news_data is not None:

            if not news_data.empty:

                st.dataframe(
                    news_data,
                    use_container_width=True
                )

                st.subheader("News Sentiment Summary")

                st.write(
                    st.session_state["sentiment_summary"]
                )

            else:
                st.info("No news articles found.")

        # ==================================================
        # EMOTION ANALYSIS
        # ==================================================

        st.header("😊 News Emotion Analysis")

        if st.button("Analyze News Emotions"):

            try:

                with st.spinner("Analyzing news emotions..."):

                    if (
                        st.session_state["news_data"] is None
                        or st.session_state["news_data"].empty
                    ):

                        emotion_news = get_stock_news(
                            company_name,
                            market=market,
                            limit=15
                        )

                        st.session_state["news_data"] = emotion_news

                    else:

                        emotion_news = st.session_state["news_data"]

                    if (
                        emotion_news is not None
                        and not emotion_news.empty
                    ):

                        emotion_data = analyze_emotions(
                            emotion_news
                        )

                        st.session_state["emotion_data"] = (
                            emotion_data
                        )

                        st.session_state["emotion_summary"] = (
                            get_emotion_summary(emotion_data)
                        )

                    else:

                        st.warning(
                            "No news available for emotion analysis."
                        )

            except Exception as emotion_error:

                st.error(
                    f"Emotion analysis failed: {emotion_error}"
                )

        if st.session_state["emotion_data"] is not None:

            st.dataframe(
                st.session_state["emotion_data"],
                use_container_width=True
            )

            st.subheader("Emotion Summary")

            st.write(
                st.session_state["emotion_summary"]
            )

        # ==================================================
        # ADVANCED RISK ANALYSIS
        # ==================================================

        st.header("⚠️ Advanced AI Risk Analysis")

        st.write(
            "Historical stock risk evaluation using eight "
            "quantitative parameters."
        )

        risk_free_rate = st.number_input(
            "Annual Risk-Free Rate (%)",
            min_value=0.0,
            max_value=20.0,
            value=0.0,
            step=0.5
        )

        if st.button("Run Advanced Risk Analysis"):

            try:

                risk_data = analyze_risk(
                    historical_data,
                    risk_free_rate=risk_free_rate / 100
                )

                st.session_state["risk_data"] = risk_data
                st.session_state["risk_rate"] = risk_free_rate / 100

                st.success("Risk analysis completed!")

            except Exception as risk_error:

                st.error(f"Risk analysis failed: {risk_error}")

        risk_data = st.session_state["risk_data"]

        if risk_data is not None:

            st.subheader("Overall Historical Risk")

            st.metric(
                "Risk Classification",
                risk_data["Risk Level"]
            )

            st.info(risk_data["Explanation"])

            risk_metrics = [
                ("Annualized Volatility (%)", "Annualized Volatility"),
                ("Maximum Drawdown (%)", "Maximum Drawdown"),
                ("Estimated Daily VaR 95 (%)", "Daily VaR 95%"),
                ("Conditional VaR 95 (%)", "Conditional VaR 95%"),
                ("Downside Deviation (%)", "Downside Deviation"),
                ("Sharpe Ratio", "Sharpe Ratio"),
                ("Sortino Ratio", "Sortino Ratio"),
                ("Calmar Ratio", "Calmar Ratio")
            ]

            st.subheader("📊 Eight Risk Parameters")

            for start in range(0, len(risk_metrics), 4):

                columns = st.columns(4)

                for column, (key, label) in zip(
                    columns,
                    risk_metrics[start:start + 4]
                ):

                    value = risk_data.get(key, None)

                    if value is not None:
                        column.metric(label, f"{float(value):.3f}")
                    else:
                        column.metric(label, "Unavailable")

            with st.expander("View Risk Calculation Formulas"):

                st.markdown("**1. Annualized Volatility**")
                st.latex(
                    r"\sigma_{annual}=\sigma_{daily}\sqrt{252}"
                )

                st.markdown("**2. Maximum Drawdown**")
                st.latex(
                    r"MDD=\min_t\left("
                    r"\frac{P_t}{\max_{s\leq t}P_s}-1\right)"
                )

                st.markdown("**3. Value at Risk (95%)**")
                st.latex(
                    r"VaR_{95}=-Q_{0.05}(R)"
                )

                st.markdown("**4. Conditional VaR (95%)**")
                st.latex(
                    r"CVaR_{95}=-E[R\mid R\leq Q_{0.05}(R)]"
                )

                st.markdown("**5. Downside Deviation**")
                st.latex(
                    r"DD=\sqrt{\frac{1}{N}"
                    r"\sum_{t=1}^{N}\min(R_t,0)^2}"
                )

                st.markdown("**6. Sharpe Ratio**")
                st.latex(
                    r"Sharpe=\frac{R_{annual}-R_f}"
                    r"\sigma_{annual}"
                )

                st.markdown("**7. Sortino Ratio**")
                st.latex(
                    r"Sortino=\frac{R_{annual}-R_f}{DD}"
                )

                st.markdown("**8. Calmar Ratio**")
                st.latex(
                    r"Calmar=\frac{R_{annual}}{|MDD|}"
                )

                st.write(
                    "P = Price, R = Daily return, Rf = Risk-free rate, "
                    "N = Number of observations, 252 = Approximate "
                    "annual trading days."
                )

            st.download_button(
                "Download Risk Analysis",
                data=pd.DataFrame([
                    {
                        "Parameter": label,
                        "Value": risk_data.get(key, "Unavailable")
                    }
                    for key, label in risk_metrics
                ]).to_csv(index=False),
                file_name="MarketPulseAI_Risk_Analysis.csv",
                mime="text/csv"
            )

            st.warning(
                "These measurements describe historical risk, "
                "not guaranteed future outcomes."
            )

        # ==================================================
        # AI RESEARCH ASSISTANT
        # ==================================================

        st.header("🧠 AI Research Assistant")

        st.write(
            "Generate a detailed company research report "
            "combining all implemented MarketPulse AI features."
        )

        st.caption(
            "For the most complete report, run model comparison, "
            "cross-validation, news analysis, emotion analysis "
            "and risk analysis first."
        )

        if st.button("Generate Company Research Report"):

            try:

                with st.spinner(
                    "Generating complete research report..."
                ):

                    research_news = st.session_state["news_data"]

                    if research_news is None:

                        research_news = get_stock_news(
                            company_name,
                            market=market,
                            limit=15
                        )

                        if research_news is None:
                            research_news = pd.DataFrame()

                        st.session_state["news_data"] = research_news

                    research_sentiment = (
                        st.session_state["sentiment_summary"]
                    )

                    if research_sentiment is None:

                        if not research_news.empty:
                            research_sentiment = (
                                get_sentiment_summary(research_news)
                            )
                        else:
                            research_sentiment = (
                                "No news sentiment available."
                            )

                        st.session_state["sentiment_summary"] = (
                            research_sentiment
                        )

                    research_risk = st.session_state["risk_data"]

                    if research_risk is None:

                        research_risk = analyze_risk(
                            historical_data,
                            risk_free_rate=st.session_state["risk_rate"]
                        )

                        st.session_state["risk_data"] = research_risk

                    research_comparison = (
                        st.session_state["model_comparison"]
                    )

                    research_cv = (
                        st.session_state["cross_validation"]
                    )

                    research_emotions = (
                        st.session_state["emotion_data"]
                    )

                    research_emotion_summary = (
                        st.session_state["emotion_summary"]
                    )

                    research_patterns = detected_patterns.copy()

                    research_pattern_summary = pattern_summary

                    research_report = generate_research_report(
                        company_name=company_name,
                        historical_data=historical_data,
                        news_data=research_news,
                        sentiment_summary=research_sentiment,
                        risk_data=research_risk,
                        model_comparison=research_comparison,
                        cross_validation=research_cv,
                        emotion_summary=research_emotion_summary,
                        emotion_data=research_emotions,
                        candlestick_patterns=research_patterns,
                        pattern_summary=research_pattern_summary
                    )

                st.success("Complete research report generated!")

                st.text_area(
                    "MarketPulse AI Company Research Report",
                    value=research_report,
                    height=650
                )

                st.download_button(
                    "📥 Download Complete Research Report",
                    data=research_report,
                    file_name="MarketPulseAI_Complete_Research_Report.txt",
                    mime="text/plain"
                )

            except Exception as research_error:

                st.error(
                    f"Research report failed: {research_error}"
                )

    except Exception as e:

        st.error(f"Something went wrong: {e}")


# ==========================================================
# FOOTER
# ==========================================================

st.divider()

st.caption(
    "MarketPulse AI | Educational AI/ML Project | "
    "Not financial advice."
)
