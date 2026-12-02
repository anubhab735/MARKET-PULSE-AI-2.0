import pandas as pd
from sklearn.ensemble import RandomForestRegressor


def predict_stock_price(data, days=7):
    if data is None or len(data) < 60:
        raise ValueError("At least 60 historical data points are required.")

    df = data[["Close"]].copy()
    for i in range(1, 6):
        df[f"Lag_{i}"] = df["Close"].shift(i)
    df = df.dropna()

    if len(df) < 30:
        raise ValueError("Not enough data to train the model.")

    X = df.drop(columns=["Close"])
    y = df["Close"]

    model = RandomForestRegressor(n_estimators=100, random_state=42, max_depth=5)
    model.fit(X, y)

    recent_prices = data["Close"].tail(5).tolist()
    predictions = []

    for _ in range(days):
        features = pd.DataFrame([recent_prices[::-1]], columns=["Lag_1", "Lag_2", "Lag_3", "Lag_4", "Lag_5"])
        predicted_price = float(model.predict(features)[0])
        predictions.append(predicted_price)
        recent_prices.append(predicted_price)
        recent_prices.pop(0)

    last_date = data.index[-1]
    future_dates = pd.bdate_range(start=last_date + pd.Timedelta(days=1), periods=days)

    return pd.DataFrame({"Date": future_dates, "Predicted Price": predictions})
