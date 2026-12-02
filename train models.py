
import numpy as np
import pandas as pd
import tensorflow as tf

from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)
from sklearn.model_selection import TimeSeriesSplit

from xgboost import XGBRegressor

from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Input
from tensorflow.keras.callbacks import EarlyStopping


# ==================================================
# SUPPORTED CROSS-VALIDATION FOLDS
# ==================================================

SUPPORTED_FOLDS = [5, 6, 7, 8, 9, 10]


# ==================================================
# CALCULATE MODEL PERFORMANCE METRICS
# ==================================================

def calculate_metrics(actual, predicted):

    actual = np.asarray(actual, dtype=float).reshape(-1)
    predicted = np.asarray(predicted, dtype=float).reshape(-1)

    mae = mean_absolute_error(actual, predicted)
    mse = mean_squared_error(actual, predicted)
    rmse = np.sqrt(mse)

    non_zero = actual != 0

    if np.any(non_zero):
        mape = np.mean(
            np.abs(
                (actual[non_zero] - predicted[non_zero])
                / actual[non_zero]
            )
        ) * 100
    else:
        mape = np.nan

    r2 = (
        r2_score(actual, predicted)
        if len(actual) >= 2
        else np.nan
    )

    return {
        "MAE": round(float(mae), 4),
        "MSE": round(float(mse), 4),
        "RMSE": round(float(rmse), 4),
        "MAPE (%)": round(float(mape), 4),
        "R2 Score": round(float(r2), 4)
    }


# ==================================================
# BUILD DEEP NEURAL NETWORK
# ==================================================

def build_dnn(input_features):

    model = Sequential([
        Input(shape=(input_features,)),
        Dense(64, activation="relu"),
        Dense(32, activation="relu"),
        Dense(16, activation="relu"),
        Dense(1)
    ])

    model.compile(
        optimizer=tf.keras.optimizers.Adam(
            learning_rate=0.0005
        ),
        loss="mean_squared_error",
        metrics=["mae"]
    )

    return model


# ==================================================
# TRAIN ONE MODEL
# ==================================================

def train_single_model(
    model_name,
    X_train,
    y_train,
    X_test
):

    y_train = np.asarray(
        y_train,
        dtype=float
    ).reshape(-1)

    # RANDOM FOREST
    if model_name == "Random Forest":

        model = RandomForestRegressor(
            n_estimators=200,
            max_depth=10,
            random_state=42,
            n_jobs=-1
        )

        model.fit(X_train, y_train)
        return model.predict(X_test)

    # LINEAR REGRESSION
    elif model_name == "Linear Regression":

        model = LinearRegression()
        model.fit(X_train, y_train)

        return model.predict(X_test)

    # XGBOOST
    elif model_name == "XGBoost":

        model = XGBRegressor(
            n_estimators=200,
            max_depth=4,
            learning_rate=0.05,
            objective="reg:squarederror",
            random_state=42,
            n_jobs=-1
        )

        model.fit(X_train, y_train)

        return model.predict(X_test)

    # DEEP NEURAL NETWORK
    elif model_name == "DNN":

        tf.keras.backend.clear_session()
        tf.keras.utils.set_random_seed(42)

        X_scaler = StandardScaler()
        y_scaler = StandardScaler()

        X_train_scaled = X_scaler.fit_transform(X_train)
        X_test_scaled = X_scaler.transform(X_test)

        y_train_scaled = y_scaler.fit_transform(
            y_train.reshape(-1, 1)
        ).flatten()

        model = build_dnn(X_train_scaled.shape[1])

        early_stopping = EarlyStopping(
            monitor="val_loss",
            patience=15,
            restore_best_weights=True
        )

        model.fit(
            X_train_scaled,
            y_train_scaled,
            epochs=150,
            batch_size=16,
            validation_split=0.1,
            callbacks=[early_stopping],
            shuffle=False,
            verbose=0
        )

        scaled_predictions = model.predict(
            X_test_scaled,
            verbose=0
        )

        predictions = y_scaler.inverse_transform(
            scaled_predictions
        ).flatten()

        return predictions

    else:

        raise ValueError(f"Unknown model: {model_name}")


# ==================================================
# 5 TO 10 FOLD TIME SERIES CROSS-VALIDATION
# ==================================================

def perform_cross_validation(
    X,
    y,
    n_splits=5
):

    # Validate selected fold count
    if n_splits not in SUPPORTED_FOLDS:

        raise ValueError(
            "Select a fold count between 5 and 10."
        )

    y = np.asarray(y, dtype=float).reshape(-1)

    if not np.all(np.isfinite(y)):

        raise ValueError(
            "Cross-validation target contains invalid values."
        )

    if not np.all(np.isfinite(X.to_numpy(dtype=float))):

        raise ValueError(
            "Cross-validation features contain invalid values."
        )

    # Keep at least 20 initial training observations
    minimum_rows = 20 + (2 * n_splits)

    if len(X) < minimum_rows:

        raise ValueError(
            f"Not enough training data for {n_splits}-fold "
            f"validation. At least {minimum_rows} rows are needed. "
            "Select a longer historical period."
        )

    # Calculate a safe test size
    test_size = min(
        len(X) // (n_splits + 1),
        (len(X) - 20) // n_splits
    )

    if test_size < 2:

        raise ValueError(
            "Each validation fold needs at least two observations. "
            "Select a longer historical period."
        )

    # Chronological time-series splitting
    splitter = TimeSeriesSplit(
        n_splits=n_splits,
        test_size=test_size
    )

    algorithms = [
        "Random Forest",
        "Linear Regression",
        "XGBoost",
        "DNN"
    ]

    fold_results = []

    # Evaluate every algorithm
    for model_name in algorithms:

        # Evaluate every selected fold
        for fold_number, (
            train_indices,
            test_indices
        ) in enumerate(
            splitter.split(X),
            start=1
        ):

            X_fold_train = X.iloc[train_indices]
            X_fold_test = X.iloc[test_indices]

            y_fold_train = y[train_indices]
            y_fold_test = y[test_indices]

            predictions = train_single_model(
                model_name,
                X_fold_train,
                y_fold_train,
                X_fold_test
            )

            metrics = calculate_metrics(
                y_fold_test,
                predictions
            )

            fold_results.append({

                "Algorithm": model_name,
                "Fold": fold_number,
                "Training Samples": len(train_indices),
                "Testing Samples": len(test_indices),
                **metrics

            })

    fold_results_df = pd.DataFrame(fold_results)

    # ==================================================
    # CALCULATE MEAN AND STANDARD DEVIATION
    # ==================================================

    summary = (
        fold_results_df
        .groupby("Algorithm")[
            ["MAE", "MSE", "RMSE", "MAPE (%)", "R2 Score"]
        ]
        .agg(["mean", "std"])
        .round(4)
    )

    summary.columns = [
        f"{metric} {statistic.upper()}"
        for metric, statistic in summary.columns
    ]

    summary = summary.reset_index()

    # Best model based on average MAE
    best_model = summary.loc[
        summary["MAE MEAN"].idxmin(),
        "Algorithm"
    ]

    return {

        "fold_results": fold_results_df,
        "summary": summary,
        "best_model": best_model,
        "n_splits": n_splits,
        "test_size": test_size

    }


# ==================================================
# TRAIN AND COMPARE FOUR MODELS
# ==================================================

def train_and_compare_models(
    dataset,
    n_splits=5
):

    X_train = dataset["X_train"]
    X_test = dataset["X_test"]

    y_train = dataset["y_train"]
    y_test = dataset["y_test"]

    if len(X_train) < 20 or len(X_test) < 2:

        raise ValueError(
            "Not enough training or testing data."
        )

    y_train_array = np.asarray(
        y_train,
        dtype=float
    ).reshape(-1)

    y_test_array = np.asarray(
        y_test,
        dtype=float
    ).reshape(-1)

    if (
        not np.all(np.isfinite(y_train_array))
        or not np.all(np.isfinite(y_test_array))
    ):

        raise ValueError(
            "Target data contains invalid values."
        )

    # ==================================================
    # TRAIN FOUR FINAL MODELS
    # ==================================================

    algorithms = [
        "Random Forest",
        "Linear Regression",
        "XGBoost",
        "DNN"
    ]

    trained_models = {}
    model_predictions = {}

    # RANDOM FOREST
    random_forest = RandomForestRegressor(
        n_estimators=200,
        max_depth=10,
        random_state=42,
        n_jobs=-1
    )

    random_forest.fit(X_train, y_train_array)

    trained_models["Random Forest"] = random_forest

    model_predictions["Random Forest"] = (
        random_forest.predict(X_test)
    )

    # LINEAR REGRESSION
    linear_regression = LinearRegression()

    linear_regression.fit(X_train, y_train_array)

    trained_models["Linear Regression"] = linear_regression

    model_predictions["Linear Regression"] = (
        linear_regression.predict(X_test)
    )

    # XGBOOST
    xgboost_model = XGBRegressor(
        n_estimators=200,
        max_depth=4,
        learning_rate=0.05,
        objective="reg:squarederror",
        random_state=42,
        n_jobs=-1
    )

    xgboost_model.fit(X_train, y_train_array)

    trained_models["XGBoost"] = xgboost_model

    model_predictions["XGBoost"] = (
        xgboost_model.predict(X_test)
    )

    # DNN
    tf.keras.backend.clear_session()
    tf.keras.utils.set_random_seed(42)

    X_scaler = StandardScaler()
    y_scaler = StandardScaler()

    X_train_scaled = X_scaler.fit_transform(X_train)
    X_test_scaled = X_scaler.transform(X_test)

    y_train_scaled = y_scaler.fit_transform(
        y_train_array.reshape(-1, 1)
    ).flatten()

    dnn_model = build_dnn(X_train_scaled.shape[1])

    early_stopping = EarlyStopping(
        monitor="val_loss",
        patience=15,
        restore_best_weights=True
    )

    dnn_model.fit(
        X_train_scaled,
        y_train_scaled,
        epochs=150,
        batch_size=16,
        validation_split=0.1,
        callbacks=[early_stopping],
        shuffle=False,
        verbose=0
    )

    dnn_scaled_predictions = dnn_model.predict(
        X_test_scaled,
        verbose=0
    )

    dnn_predictions = y_scaler.inverse_transform(
        dnn_scaled_predictions
    ).flatten()

    trained_models["DNN"] = dnn_model
    model_predictions["DNN"] = dnn_predictions

    # ==================================================
    # FINAL MODEL COMPARISON
    # ==================================================

    results = []

    for model_name in algorithms:

        metrics = calculate_metrics(
            y_test_array,
            model_predictions[model_name]
        )

        results.append({
            "Algorithm": model_name,
            **metrics
        })

    comparison = pd.DataFrame(results)

    comparison = comparison.sort_values(
        by="MAE",
        ascending=True
    ).reset_index(drop=True)

    # ==================================================
    # PREDICTION DATA
    # ==================================================

    test_index = (
        X_test.index
        if hasattr(X_test, "index")
        else range(len(y_test_array))
    )

    prediction_data = pd.DataFrame(
        {"Actual": y_test_array},
        index=test_index
    )

    for model_name, predictions in model_predictions.items():

        prediction_data[model_name] = predictions

    best_model = comparison.iloc[0]["Algorithm"]

    # ==================================================
    # SELECTABLE CROSS-VALIDATION
    # ==================================================

    cross_validation = perform_cross_validation(
        X_train,
        y_train_array,
        n_splits=n_splits
    )

    return {

        "comparison": comparison,
        "predictions": prediction_data,
        "best_model": best_model,
        "trained_models": trained_models,
        "model_predictions": model_predictions,
        "X_scaler": X_scaler,
        "y_scaler": y_scaler,
        "cross_validation": cross_validation

    }
