# 📈 MarketPulse AI

**An interactive, educational stock-market research dashboard built with Python and Streamlit.**

Explore historical stock data, inspect candlestick patterns, review market news sentiment, examine historical risk metrics, and compare four machine-learning approaches in one place.

<p align="center">
  <a href="https://market-pulse-ai-20-xgpyuqma7vvufcevoqvn5z.streamlit.app/"><strong>🚀 Open the Live MarketPulse AI App</strong></a>
</p>

---

## ✨ What can you do with MarketPulse AI?

MarketPulse AI brings several stock-research tools together in an easy-to-use dashboard.

| Feature | What it does |
| --- | --- |
| 🌍 Indian and US markets | Choose a supported company from the India or USA company list. |
| 📊 Historical overview | Review available closing-price history and historical price changes. |
| 📈 Interactive charts | Explore historical price charts and candlestick charts. |
| 🕯️ Candlestick patterns | Identify selected candlestick patterns and view a pattern summary. |
| 🤖 Experimental price estimate | Generate an experimental Random Forest-based price estimate for a selected number of future days. |
| 🧠 Four-model comparison | Compare Random Forest, Linear Regression, XGBoost, and a Deep Neural Network (DNN). |
| 🔬 Time-series validation | Evaluate models using chronological Time Series Cross-Validation (5–10 folds). |
| 📏 Model evaluation | Compare MAE, MSE, RMSE, MAPE, and R² score. |
| 📰 News sentiment | Review recent company headlines and their sentiment classification. |
| 💭 Emotion analysis | Explore keyword-based emotion categories detected in news text. |
| ⚠️ Historical risk analysis | Review historical volatility, maximum drawdown, and estimated Value at Risk (VaR). |
| 📝 Research report | Generate a text report combining available historical, news, sentiment, and risk information. |
| 📥 Export | Download supported analysis results as CSV files. |

> **Note:** The dashboard's experimental Random Forest forecast and the four-model comparison are separate features. The comparison evaluates four models on a historical test set; it does not guarantee future prediction accuracy.

## 🧠 Machine-learning models

The model comparison module evaluates four regression algorithms:

1. **Random Forest** — an ensemble of decision trees.
2. **Linear Regression** — a simple statistical baseline.
3. **XGBoost** — gradient-boosted decision trees.
4. **Deep Neural Network (DNN)** — a feed-forward neural network.

The dashboard reports these evaluation metrics:

| Metric | Meaning | Preferred direction |
| --- | --- | --- |
| MAE | Mean Absolute Error | Lower |
| MSE | Mean Squared Error | Lower |
| RMSE | Root Mean Squared Error | Lower |
| MAPE | Mean Absolute Percentage Error | Lower |
| R² | Coefficient of determination | Higher |

The model-comparison workflow uses chronological data splitting and time-series cross-validation to reduce the risk of training on future observations. The best-performing model is selected by the evaluation results for that dataset and period; it should not be interpreted as a guarantee of future performance.

## 🛠️ Built with

- **Python**
- **Streamlit** — interactive web dashboard
- **Pandas and NumPy** — data handling
- **Plotly** — interactive charts
- **scikit-learn** — Random Forest, Linear Regression, scaling, and evaluation
- **XGBoost** — gradient boosting
- **TensorFlow / Keras** — DNN model
- **yfinance** — historical market-data retrieval
- **Feedparser** — news RSS parsing
- **VADER Sentiment** — news sentiment scoring

## 🚀 Run the project locally

### 1. Clone this repository

```bash
git clone https://github.com/anubhab735/MARKET-PULSE-AI-2.0.git
cd MARKET-PULSE-AI-2.0
```

### 2. Create a virtual environment

**Windows PowerShell**

```powershell
py -m venv .venv
.\.venv\Scripts\Activate.ps1
```

If PowerShell blocks activation, you can run the project using the virtual environment's Python executable directly (shown below), without activating it.

**macOS / Linux**

```bash
python3 -m venv .venv
source .venv/bin/activate
```

### 3. Install dependencies

```bash
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

### 4. Start the Streamlit dashboard

```bash
python -m streamlit run app.py
```

On Windows, if you did not activate the virtual environment, use:

```powershell
.\.venv\Scripts\python.exe -m streamlit run app.py
```

Streamlit will display a local URL (usually `http://localhost:8501`) to open in your browser.

## 📂 Project structure

```text
MARKET-PULSE-AI-2.0/
├── app.py
├── requirements.txt
├── modules/
│   ├── __init__.py
│   ├── stock_data.py
│   ├── prediction.py
│   ├── train_models.py
│   ├── news_analysis.py
│   ├── emotion_analysis.py
│   ├── risk_analysis.py
│   ├── research_assistant.py
│   └── candlestick_analysis.py
└── data/
    ├── india_stocks.csv       # optional company list
    └── usa_stocks.csv         # optional company list
```

The company-list CSV files are optional in the current implementation: if they are not present, the stock-data module uses a smaller built-in fallback list. Add the generated CSV files to the `data/` directory if you want to use the larger company lists.

## 📊 How to use the dashboard

1. Open the [live app](https://market-pulse-ai-20-xgpyuqma7vvufcevoqvn5z.streamlit.app/) or run it locally.
2. Select **India** or **USA** from the sidebar.
3. Choose a company and a historical period.
4. Explore the historical overview and charts.
5. Use the prediction section to generate an experimental estimate.
6. Run the **Four Algorithm Comparison** to compare the four models.
7. Review the cross-validation summary and evaluation metrics.
8. Explore candlestick, news sentiment, emotion, and historical risk analysis.
9. Download available CSV results when needed.

## ⚠️ Data, limitations, and responsible use

- Historical market data is retrieved through Yahoo Finance using `yfinance`. Availability, coverage, and update timing depend on the upstream provider.
- News headlines and sentiment classifications may be incomplete, delayed, or inaccurate.
- Emotion analysis is a keyword-based heuristic; it is not a full understanding of context, sarcasm, or financial meaning.
- Candlestick pattern detection is rule-based and does not establish what a stock will do next.
- Historical risk measures describe past observations and do not capture every possible future event.
- Machine-learning models can overfit, and results can change with the selected company, date range, and market conditions.
- This project is a learning and research prototype, not a production-grade financial system.

## 🧭 Future improvements

- Expand and regularly validate the company universe.
- Add stronger walk-forward evaluation and baseline comparisons.
- Improve news-source coverage and contextual emotion analysis.
- Add automated tests and clearer data-quality checks.
- Improve model interpretability and reporting.

## 👩‍💻 Contributing

Suggestions, bug reports, and improvements are welcome. Please open an issue to describe a problem or propose a feature before submitting substantial changes.

## 📄 License

No license has been specified in this repository yet. Unless a license is added, the default copyright rules apply.

## ⚖️ Disclaimer

**MarketPulse AI is an educational project only.** It does not provide financial, investment, tax, or legal advice, and it does not recommend buying or selling any security. Predictions, sentiment labels, model scores, and risk estimates are experimental and may be inaccurate. Do not use this application as the sole basis for financial decisions.
