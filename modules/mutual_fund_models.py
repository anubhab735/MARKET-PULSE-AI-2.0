"""Chronological five-model comparison for Indian mutual-fund NAV history.

The models estimate the next available NAV from information available on the
current and previous observations. Classification metrics measure the
predicted direction (up/down), not investment success.
"""

import numpy as np
import pandas as pd

from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    f1_score,
    mean_absolute_error,
    mean_squared_error,
    precision_recall_curve,
    precision_score,
    r2_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.neighbors import KNeighborsRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVR


def _make_features(nav_data):
    """Create leakage-safe lag and rolling features for next-observation NAV."""
    frame = nav_data[["Date", "NAV"]].copy()
    frame["Base_NAV"] = frame["NAV"]
    for lag in range(1, 6):
        frame[f"Lag_{lag}"] = frame["NAV"].shift(lag)
    frame["Return_1"] = frame["NAV"].pct_change(1)
    frame["Return_5"] = frame["NAV"].pct_change(5)
    frame["Rolling_Mean_5"] = frame["NAV"].rolling(5).mean()
    frame["Rolling_Std_5"] = frame["NAV"].rolling(5).std()
    frame["Target_NAV"] = frame["NAV"].shift(-1)
    frame["Target_Date"] = frame["Date"].shift(-1)
    frame = frame.replace([np.inf, -np.inf], np.nan).dropna().reset_index(drop=True)
    return frame


def _build_models():
    return {
        "Linear Regression": LinearRegression(),
        "Random Forest": RandomForestRegressor(
            n_estimators=200, max_depth=8, min_samples_leaf=2,
            random_state=42, n_jobs=-1
        ),
        "Gradient Boosting": GradientBoostingRegressor(
            n_estimators=150, learning_rate=0.04, max_depth=2,
            loss="huber", random_state=42
        ),
        "Support Vector Regression": make_pipeline(
            StandardScaler(), SVR(C=10.0, epsilon=0.01, kernel="rbf")
        ),
        "K-Nearest Neighbours": make_pipeline(
            StandardScaler(), KNeighborsRegressor(n_neighbors=5, weights="distance")
        ),
    }


def compare_mutual_funds(selected_funds, test_fraction=0.20):
    """Compare five regressors for each selected fund using a chronological split.

    Returns a list of result dictionaries with metrics, prediction errors,
    ROC curves and precision-recall curves for directional classification.
    """
    if not selected_funds:
        raise ValueError("Select at least one mutual fund before running comparison.")
    if not 0.10 <= float(test_fraction) <= 0.40:
        raise ValueError("Test fraction must be between 0.10 and 0.40.")

    results = []
    for fund in selected_funds:
        scheme_code = str(fund["scheme_code"])
        scheme_name = str(fund["scheme_name"])
        nav_data = fund.get("nav_data")

        if not isinstance(nav_data, pd.DataFrame) or nav_data.empty:
            raise ValueError(f"Historical NAV data is missing for {scheme_name}.")

        dataset = _make_features(nav_data)
        if len(dataset) < 50:
            raise ValueError(
                f"Not enough usable observations for {scheme_name} after feature creation."
            )

        feature_columns = [
            "Base_NAV", "Lag_1", "Lag_2", "Lag_3", "Lag_4", "Lag_5",
            "Return_1", "Return_5", "Rolling_Mean_5", "Rolling_Std_5",
        ]
        split = int(len(dataset) * (1.0 - float(test_fraction)))
        split = max(30, min(split, len(dataset) - 10))
        train = dataset.iloc[:split]
        test = dataset.iloc[split:]
        X_train = train[feature_columns]
        X_test = test[feature_columns]
        y_train = train["Target_NAV"].to_numpy(dtype=float)
        y_test = test["Target_NAV"].to_numpy(dtype=float)
        base_nav = test["Base_NAV"].to_numpy(dtype=float)
        actual_direction = (y_test > base_nav).astype(int)

        metrics_rows = []
        prediction_frames = []
        roc_curves = {}
        pr_curves = {}

        for model_name, model in _build_models().items():
            model.fit(X_train, y_train)
            predicted = np.asarray(model.predict(X_test), dtype=float)
            predicted = np.maximum(predicted, 0.0)
            predicted_direction = (predicted > base_nav).astype(int)
            direction_score = predicted - base_nav

            mae = float(mean_absolute_error(y_test, predicted))
            rmse = float(np.sqrt(mean_squared_error(y_test, predicted)))
            r2 = float(r2_score(y_test, predicted)) if len(y_test) > 1 else np.nan
            row = {
                "Model": model_name,
                "MAE": mae,
                "RMSE": rmse,
                "R2": r2,
                "Directional Accuracy (%)": float(accuracy_score(actual_direction, predicted_direction) * 100),
                "Precision": float(precision_score(actual_direction, predicted_direction, zero_division=0)),
                "Recall": float(recall_score(actual_direction, predicted_direction, zero_division=0)),
                "F1 Score": float(f1_score(actual_direction, predicted_direction, zero_division=0)),
                "ROC-AUC": np.nan,
                "PR-AUC": np.nan,
            }

            if len(np.unique(actual_direction)) == 2:
                row["ROC-AUC"] = float(roc_auc_score(actual_direction, direction_score))
                row["PR-AUC"] = float(average_precision_score(actual_direction, direction_score))
                fpr, tpr, _ = roc_curve(actual_direction, direction_score)
                precision_values, recall_values, _ = precision_recall_curve(
                    actual_direction, direction_score
                )
                roc_curves[model_name] = {
                    "FPR": fpr.tolist(), "TPR": tpr.tolist(),
                    "AUC": row["ROC-AUC"],
                }
                pr_curves[model_name] = {
                    "Recall": recall_values.tolist(),
                    "Precision": precision_values.tolist(),
                    "AUC": row["PR-AUC"],
                }

            metrics_rows.append(row)
            prediction_frames.append(pd.DataFrame({
                "Date": test["Target_Date"].to_numpy(),
                "Fund": scheme_name,
                "Scheme Code": scheme_code,
                "Model": model_name,
                "Actual NAV": y_test,
                "Predicted NAV": predicted,
                "Prediction Error": y_test - predicted,
                "Absolute Error": np.abs(y_test - predicted),
                "Actual Direction": actual_direction,
                "Predicted Direction": predicted_direction,
            }))

        metrics = pd.DataFrame(metrics_rows).sort_values(
            "MAE", ascending=True
        ).reset_index(drop=True)
        predictions = pd.concat(prediction_frames, ignore_index=True)
        results.append({
            "scheme_code": scheme_code,
            "scheme_name": scheme_name,
            "observations": len(nav_data),
            "training_observations": len(train),
            "testing_observations": len(test),
            "metrics": metrics,
            "predictions": predictions,
            "roc_curves": roc_curves,
            "pr_curves": pr_curves,
        })

    return results
