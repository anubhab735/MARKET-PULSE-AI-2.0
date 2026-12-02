import numpy as np
import pandas as pd
import tensorflow as tf

from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import TimeSeriesSplit
from xgboost import XGBRegressor
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Input
from tensorflow.keras.callbacks import EarlyStopping

SUPPORTED_FOLDS = [5, 6, 7, 8, 9, 10]


def calculate_metrics(actual, predicted):
    actual = np.asarray(actual, dtype=float).reshape(-1)
    predicted = np.asarray(predicted, dtype=float).reshape(-1)
    mae = mean_absolute_error(actual, predicted)
    mse = mean_squared_error(actual, predicted)
    rmse = np.sqrt(mse)
    non_zero = actual != 0
    mape = np.mean(np.abs((actual[non_zero] - predicted[non_zero]) / actual[non_zero])) * 100 if np.any(non_zero) else np.nan
    r2 = r2_score(actual, predicted) if len(actual) >= 2 else np.nan
    return {"MAE": round(float(mae), 4), "MSE": round(float(mse), 4), "RMSE": round(float(rmse), 4), "MAPE (%)": round(float(mape), 4), "R2 Score": round(float(r2), 4)}


def build_dnn(input_features):
    model = Sequential([Input(shape=(input_features,)), Dense(64, activation="relu"), Dense(32, activation="relu"), Dense(16, activation="relu"), Dense(1)])
    model.compile(optimizer=tf.keras.optimizers.Adam(learning_rate=0.0005), loss="mean_squared_error", metrics=["mae"])
    return model


def train_single_model(model_name, X_train, y_train, X_test):
    y_train = np.asarray(y_train, dtype=float).reshape(-1)
    if model_name == "Random Forest":
        model = RandomForestRegressor(n_estimators=200, max_depth=10, random_state=42, n_jobs=-1)
        model.fit(X_train, y_train)
        return model.predict(X_test)
    if model_name == "Linear Regression":
        model = LinearRegression().fit(X_train, y_train)
        return model.predict(X_test)
    if model_name == "XGBoost":
        model = XGBRegressor(n_estimators=200, max_depth=4, learning_rate=0.05, objective="reg:squarederror", random_state=42, n_jobs=-1)
        model.fit(X_train, y_train)
        return model.predict(X_test)
    if model_name == "DNN":
        tf.keras.backend.clear_session()
        tf.keras.utils.set_random_seed(42)
        xs, ys = StandardScaler(), StandardScaler()
        x_train = xs.fit_transform(X_train)
        x_test = xs.transform(X_test)
        y_scaled = ys.fit_transform(y_train.reshape(-1, 1)).ravel()
        model = build_dnn(x_train.shape[1])
        callback = EarlyStopping(monitor="val_loss", patience=15, restore_best_weights=True)
        model.fit(x_train, y_scaled, epochs=150, batch_size=16, validation_split=0.1, callbacks=[callback], shuffle=False, verbose=0)
        return ys.inverse_transform(model.predict(x_test, verbose=0)).ravel()
    raise ValueError(f"Unknown model: {model_name}")


def perform_cross_validation(X, y, n_splits=5):
    if n_splits not in SUPPORTED_FOLDS:
        raise ValueError("Select a fold count between 5 and 10.")
    y = np.asarray(y, dtype=float).reshape(-1)
    minimum_rows = 20 + (2 * n_splits)
    if len(X) < minimum_rows:
        raise ValueError(f"Not enough training data for {n_splits}-fold validation. At least {minimum_rows} rows are needed.")
    test_size = min(len(X) // (n_splits + 1), (len(X) - 20) // n_splits)
    if test_size < 2:
        raise ValueError("Each validation fold needs at least two observations.")
    splitter = TimeSeriesSplit(n_splits=n_splits, test_size=test_size)
    algorithms = ["Random Forest", "Linear Regression", "XGBoost", "DNN"]
    rows = []
    for model_name in algorithms:
        for fold, (train_idx, test_idx) in enumerate(splitter.split(X), start=1):
            predictions = train_single_model(model_name, X.iloc[train_idx], y[train_idx], X.iloc[test_idx])
            metrics = calculate_metrics(y[test_idx], predictions)
            rows.append({"Algorithm": model_name, "Fold": fold, "Training Samples": len(train_idx), "Testing Samples": len(test_idx), **metrics})
    fold_results = pd.DataFrame(rows)
    summary = fold_results.groupby("Algorithm")[["MAE", "MSE", "RMSE", "MAPE (%)", "R2 Score"]].agg(["mean", "std"]).round(4)
    summary.columns = [f"{metric} {stat.upper()}" for metric, stat in summary.columns]
    summary = summary.reset_index()
    best_model = summary.loc[summary["MAE MEAN"].idxmin(), "Algorithm"]
    return {"fold_results": fold_results, "summary": summary, "best_model": best_model, "n_splits": n_splits, "test_size": test_size}


def train_and_compare_models(dataset, n_splits=5):
    X_train, X_test = dataset["X_train"], dataset["X_test"]
    y_train = np.asarray(dataset["y_train"], dtype=float).reshape(-1)
    y_test = np.asarray(dataset["y_test"], dtype=float).reshape(-1)
    if len(X_train) < 20 or len(X_test) < 2:
        raise ValueError("Not enough training or testing data.")
    if not np.all(np.isfinite(y_train)) or not np.all(np.isfinite(y_test)):
        raise ValueError("Target data contains invalid values.")

    algorithms = ["Random Forest", "Linear Regression", "XGBoost", "DNN"]
    trained, predictions = {}, {}

    rf = RandomForestRegressor(n_estimators=200, max_depth=10, random_state=42, n_jobs=-1).fit(X_train, y_train)
    trained["Random Forest"] = rf
    predictions["Random Forest"] = rf.predict(X_test)

    lr = LinearRegression().fit(X_train, y_train)
    trained["Linear Regression"] = lr
    predictions["Linear Regression"] = lr.predict(X_test)

    xgb = XGBRegressor(n_estimators=200, max_depth=4, learning_rate=0.05, objective="reg:squarederror", random_state=42, n_jobs=-1).fit(X_train, y_train)
    trained["XGBoost"] = xgb
    predictions["XGBoost"] = xgb.predict(X_test)

    tf.keras.backend.clear_session()
    tf.keras.utils.set_random_seed(42)
    xs, ys = StandardScaler(), StandardScaler()
    x_train_scaled = xs.fit_transform(X_train)
    x_test_scaled = xs.transform(X_test)
    y_train_scaled = ys.fit_transform(y_train.reshape(-1, 1)).ravel()
    dnn = build_dnn(x_train_scaled.shape[1])
    callback = EarlyStopping(monitor="val_loss", patience=15, restore_best_weights=True)
    dnn.fit(x_train_scaled, y_train_scaled, epochs=150, batch_size=16, validation_split=0.1, callbacks=[callback], shuffle=False, verbose=0)
    predictions["DNN"] = ys.inverse_transform(dnn.predict(x_test_scaled, verbose=0)).ravel()
    trained["DNN"] = dnn

    rows = [{"Algorithm": name, **calculate_metrics(y_test, predictions[name])} for name in algorithms]
    comparison = pd.DataFrame(rows).sort_values("MAE", ascending=True).reset_index(drop=True)
    index = X_test.index if hasattr(X_test, "index") else range(len(y_test))
    prediction_data = pd.DataFrame({"Actual": y_test}, index=index)
    for name in algorithms:
        prediction_data[name] = predictions[name]

    cv = perform_cross_validation(X_train, y_train, n_splits=n_splits)
    return {"comparison": comparison, "predictions": prediction_data, "best_model": comparison.iloc[0]["Algorithm"], "trained_models": trained, "model_predictions": predictions, "cross_validation": cv, "X_scaler": xs, "y_scaler": ys}
