from typing import Any

import pandas as pd


CLASSIFICATION_ALGORITHMS = [
    ("logistic_regression", "Logistic Regression", "Fast, calibrated linear baseline with interpretable coefficients."),
    ("decision_tree", "Decision Tree", "Non-linear rule-based tree capturing simple feature thresholds."),
    ("random_forest", "Random Forest", "Variance-reducing bagging ensemble resilient to noisy tabular features."),
    ("adaboost", "AdaBoost", "Sequential boosting ensemble focusing on hard-to-classify observations."),
    ("gradient_boosting", "Gradient Boosting", "Stage-wise additive trees effective on structured medium-sized datasets."),
    ("xgboost", "XGBoost", "Regularized histogram gradient boosting optimized for tabular performance."),
    ("catboost", "CatBoost", "Symmetric trees with native handling of high-signal categoricals and interactions."),
]

REGRESSION_ALGORITHMS = [
    ("linear_regression", "Linear Regression", "Interpretable linear baseline with fast coefficient estimation."),
    ("decision_tree_regressor", "Decision Tree Regressor", "Captures non-linear piecewise numeric relationships."),
    ("random_forest_regressor", "Random Forest Regressor", "Robust ensemble reducing variance across mixed tabular features."),
    ("xgboost_regressor", "XGBoost Regressor", "Regularized gradient boosted trees for accurate continuous predictions."),
    ("catboost_regressor", "CatBoost Regressor", "Ordered boosting trees strong on mixed numeric and categorical inputs."),
]

CLUSTERING_ALGORITHMS = [
    ("kmeans", "K-Means", "Centroid-based partitioning with automatic k=2..6 selection via Silhouette score."),
    ("dbscan", "DBSCAN", "Density-based clustering capable of isolating noise points and irregular shapes."),
    ("agglomerative", "Hierarchical Clustering", "Agglomerative ward-linkage hierarchy suited for small-to-medium sample sizes."),
]

TIME_SERIES_ALGORITHMS = [
    ("arima", "ARIMA", "Autoregressive integrated moving average modeling temporal autocorrelation and trend."),
    ("exponential_smoothing", "Holt-Winters / ETS", "Exponential smoothing capturing level and damped/additive trend."),
    ("lag_ridge", "Autoregressive Lag Ridge", "Lagged rolling-window linear model regularized for multi-step forecasting."),
]

ANOMALY_ALGORITHMS = [
    ("isolation_forest", "Isolation Forest", "Tree-isolation ensemble effective on high-dimensional numeric & encoded features."),
    ("local_outlier_factor", "Local Outlier Factor", "Density-based local neighborhood scoring (novelty=True for unseen inference)."),
]


def recommend_algorithms(
    task_type: str,
    df: pd.DataFrame,
    profile: dict[str, Any],
    target_column: str | None = None,
) -> list[dict[str, Any]]:
    n_rows = profile["row_count"]
    n_cat = len(profile["categorical_columns"])
    n_num = len(profile["numeric_columns"])
    items: list[dict[str, Any]] = []

    if task_type == "classification":
        n_classes = int(df[target_column].nunique(dropna=True)) if target_column and target_column in df.columns else 2
        for algo_id, label, desc in CLASSIFICATION_ALGORITHMS:
            recommended = True
            suitable = True
            skipped_reason = None
            reason = desc
            if algo_id == "adaboost" and n_rows > 50_000:
                recommended = False
                reason = "Usable, though gradient boosted trees scale faster above 50K rows."
            elif algo_id in {"xgboost", "catboost", "random_forest"}:
                recommended = True
                reason = (
                    f"{desc} Recommended for {n_rows:,} rows ({n_num} numeric, {n_cat} categorical, {n_classes} classes)."
                )
            elif algo_id == "gradient_boosting" and n_rows > 35_000:
                recommended = False
                reason = "XGBoost/CatBoost preferred over sklearn GradientBoosting above 35K rows for speed."
            items.append({
                "id": algo_id,
                "label": label,
                "suitable": suitable,
                "recommended": recommended,
                "reason": reason,
                "skipped_reason": skipped_reason,
            })

    elif task_type == "regression":
        for algo_id, label, desc in REGRESSION_ALGORITHMS:
            recommended = algo_id in {"linear_regression", "random_forest_regressor", "xgboost_regressor", "catboost_regressor"}
            if n_rows < 50 and algo_id in {"xgboost_regressor", "catboost_regressor"}:
                recommended = False
            items.append({
                "id": algo_id,
                "label": label,
                "suitable": True,
                "recommended": recommended,
                "reason": desc,
                "skipped_reason": None,
            })

    elif task_type == "clustering":
        for algo_id, label, desc in CLUSTERING_ALGORITHMS:
            suitable = True
            recommended = True
            skipped_reason = None
            reason = desc
            if algo_id == "agglomerative" and n_rows > 5_000:
                suitable = False
                recommended = False
                skipped_reason = f"Hierarchical clustering requires O(n²) memory and is skipped above 5,000 rows (dataset has {n_rows:,})."
                reason = skipped_reason
            elif algo_id == "dbscan" and n_rows > 25_000:
                recommended = False
                reason = "DBSCAN is available on a capped sample above 25K rows; K-Means is faster for large tables."
            items.append({
                "id": algo_id,
                "label": label,
                "suitable": suitable,
                "recommended": recommended,
                "reason": reason,
                "skipped_reason": skipped_reason,
            })

    elif task_type == "time_series":
        for algo_id, label, desc in TIME_SERIES_ALGORITHMS:
            suitable = True
            recommended = True
            skipped_reason = None
            if n_rows < 20:
                suitable = False
                recommended = False
                skipped_reason = "Fewer than 20 time-series observations available."
            items.append({
                "id": algo_id,
                "label": label,
                "suitable": suitable,
                "recommended": recommended,
                "reason": desc,
                "skipped_reason": skipped_reason,
            })

    elif task_type == "anomaly_detection":
        for algo_id, label, desc in ANOMALY_ALGORITHMS:
            suitable = True
            recommended = True
            skipped_reason = None
            if algo_id == "local_outlier_factor" and n_rows > 25_000:
                recommended = False
                desc = "LOF is slower above 25K rows; Isolation Forest scales better."
            items.append({
                "id": algo_id,
                "label": label,
                "suitable": suitable,
                "recommended": recommended,
                "reason": desc,
                "skipped_reason": skipped_reason,
            })
    else:
        raise ValueError(f"Unsupported task type '{task_type}'.")

    return items
