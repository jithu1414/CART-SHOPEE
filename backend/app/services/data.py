from functools import lru_cache

import numpy as np
import pandas as pd

from app.core.config import DATA_PATH

TARGET = "cart_abandoned"
REQUIRED_COLUMNS = [
    "session_id", "customer_id", "session_timestamp", "state", "city", "pincode",
    "product_category", "device_type", "traffic_source", "visitor_type",
    "items_in_cart", "cart_value_inr", "discount_percent", "coupon_used",
    "pages_viewed", "product_views", "session_duration_sec", "time_to_checkout_sec",
    "previous_purchases", "days_since_last_visit", "payment_method_selected",
    "delivery_fee_inr", "stock_available", "hour_of_day", "day_of_week", "month",
    "is_weekend", "purchase_completed", "synthetic_nudge_response", TARGET,
]
EXCLUDED_FEATURES = {
    "session_id", "customer_id", "pincode", "session_timestamp",
    "purchase_completed", "synthetic_nudge_response", TARGET,
}
CATEGORICAL_FEATURES = [
    "state", "city", "product_category", "device_type", "traffic_source",
    "visitor_type", "coupon_used", "payment_method_selected", "stock_available",
    "day_of_week", "month", "is_weekend",
]
NUMERIC_FEATURES = [
    "items_in_cart", "cart_value_inr", "discount_percent", "pages_viewed",
    "product_views", "session_duration_sec", "time_to_checkout_sec",
    "previous_purchases", "days_since_last_visit", "delivery_fee_inr", "hour_of_day",
]
FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES


@lru_cache(maxsize=1)
def get_dataset():
    if not DATA_PATH.is_file():
        raise FileNotFoundError(
            f"Synthetic CartSense dataset not found at {DATA_PATH}. "
            "Place cartsense_synthetic_cart_sessions_100k.csv in backend/data."
        )
    df = pd.read_csv(
        DATA_PATH,
        dtype={"session_id": "string", "customer_id": "string", "pincode": "string"},
    )
    missing_columns = sorted(set(REQUIRED_COLUMNS) - set(df.columns))
    if missing_columns:
        raise ValueError(f"Dataset is missing required columns: {', '.join(missing_columns)}")
    df["session_timestamp"] = pd.to_datetime(df["session_timestamp"], errors="coerce", utc=True)
    target = pd.to_numeric(df[TARGET], errors="coerce")
    if target.isna().any() or not target.isin([0, 1]).all():
        raise ValueError("cart_abandoned must contain only non-null 0/1 labels.")
    df[TARGET] = target.astype("int8")
    return df


def clear_dataset_cache():
    get_dataset.cache_clear()


def simulator_defaults():
    df = get_dataset()
    defaults = {}
    integer_features = {
        "items_in_cart", "pages_viewed", "product_views", "previous_purchases", "hour_of_day",
    }
    binary_features = {"coupon_used", "stock_available", "is_weekend"}

    for column in NUMERIC_FEATURES:
        median = pd.to_numeric(df[column], errors="coerce").median()
        if pd.isna(median):
            raise ValueError(f"No numeric values available for simulator feature '{column}'.")
        defaults[column] = int(round(median)) if column in integer_features else float(median)

    for column in CATEGORICAL_FEATURES:
        values = df[column].dropna().mode()
        if values.empty:
            raise ValueError(f"No category values available for simulator feature '{column}'.")
        value = values.iloc[0]
        if column in binary_features:
            defaults[column] = str(value).strip().lower() in {"1", "1.0", "true", "yes", "y"}
        else:
            defaults[column] = str(value).strip() if pd.notna(value) else "__missing__"

    return defaults


def _rate_rows(frame, column):
    grouped = frame.groupby(column, dropna=False, observed=True)[TARGET].agg(["count", "mean"])
    grouped = grouped.reset_index().rename(columns={column: "name", "count": "sessions", "mean": "abandonment_rate"})
    return [
        {
            "name": "Unknown" if pd.isna(row["name"]) else str(row["name"]),
            "sessions": int(row["sessions"]),
            "abandonment_rate": float(row["abandonment_rate"]),
        }
        for _, row in grouped.iterrows()
    ]


def overview():
    df = get_dataset()
    abandoned = int(df[TARGET].sum())
    sessions = len(df)
    timestamps = df["session_timestamp"].dropna()
    average_cart_value = pd.to_numeric(df["cart_value_inr"], errors="coerce").mean()
    return {
        "dataset_name": DATA_PATH.name,
        "dataset_type": "synthetic",
        "total_sessions": sessions,
        "expected_sessions": 100_000,
        "expected_session_count_matches": sessions == 100_000,
        "abandoned_sessions": abandoned,
        "completed_purchases": int(sessions - abandoned),
        "abandonment_rate": abandoned / sessions if sessions else 0,
        "purchase_completion_rate": 1 - abandoned / sessions if sessions else 0,
        "average_cart_value_inr": float(average_cart_value) if pd.notna(average_cart_value) else None,
        "duplicate_rows": int(df.duplicated().sum()),
        "missing_cells": int(df.isna().sum().sum()),
        "invalid_timestamps": int(df["session_timestamp"].isna().sum()),
        "timestamp_start": timestamps.min().isoformat() if not timestamps.empty else None,
        "timestamp_end": timestamps.max().isoformat() if not timestamps.empty else None,
        "column_count": int(df.shape[1]),
        "target_label": "cart_abandoned (1 = abandoned, 0 = purchase completed)",
        "dataset_note": "All session records and model outcomes are synthetic; results are not real-world customer performance.",
    }


def target_distribution():
    counts = get_dataset()[TARGET].value_counts()
    return [
        {"name": "Cart abandoned", "value": int(counts.get(1, 0))},
        {"name": "Purchase completed", "value": int(counts.get(0, 0))},
    ]


def dataset_columns():
    df = get_dataset()
    return {
        "columns": [
            {
                "name": column,
                "dtype": str(df[column].dtype),
                "missing": int(df[column].isna().sum()),
                "unique": int(df[column].nunique(dropna=True)),
                "used_for_training": column in FEATURES,
                "excluded_reason": (
                    "identifier or target leakage"
                    if column in {"session_id", "customer_id", "purchase_completed", "synthetic_nudge_response", TARGET}
                    else "timestamp is used only for chronological splitting"
                    if column == "session_timestamp"
                    else "high-cardinality location identifier; omitted to reduce privacy and overfit risk"
                    if column == "pincode"
                    else None
                ),
            }
            for column in df.columns
        ],
        "feature_count": len(FEATURES),
        "excluded_columns": sorted(EXCLUDED_FEATURES),
    }


def eda_summary():
    df = get_dataset()
    descriptive = df[NUMERIC_FEATURES].describe().to_dict()
    return {
        **overview(),
        "shape": {"rows": int(df.shape[0]), "columns": int(df.shape[1])},
        "dtypes": {key: int(value) for key, value in df.dtypes.astype(str).value_counts().items()},
        "class_distribution": target_distribution(),
        "duplicate_session_ids": int(df["session_id"].duplicated().sum()),
        "duplicate_customer_ids": int(df["customer_id"].duplicated().sum()),
        "categorical_cardinality": {
            column: int(df[column].nunique(dropna=True)) for column in CATEGORICAL_FEATURES
        },
        "numeric_summary": {
            column: {
                statistic: float(value) if pd.notna(value) else None
                for statistic, value in statistics.items()
            }
            for column, statistics in descriptive.items()
        },
        "chronological_split_available": bool(df["session_timestamp"].notna().all()),
        "customer_repetition_note": (
            "Repeated customers are kept within the earliest chronological partition only; "
            "overlapping customers are purged from later partitions."
        ),
    }


def eda_charts():
    df = get_dataset()
    categorical_charts = {
        field: _rate_rows(df, field)
        for field in ("device_type", "product_category", "visitor_type", "traffic_source", "payment_method_selected")
    }
    monthly = df.assign(month_period=df["session_timestamp"].dt.tz_convert(None).dt.to_period("M").astype(str))
    monthly_rows = _rate_rows(monthly, "month_period")
    cart_values = pd.to_numeric(df["cart_value_inr"], errors="coerce").dropna()
    histogram, edges = np.histogram(cart_values, bins=12) if not cart_values.empty else ([], [])
    page_count = pd.to_numeric(df["pages_viewed"], errors="coerce")
    session_duration = pd.to_numeric(df["session_duration_sec"], errors="coerce")
    weekend_flag = df["is_weekend"].map(
        lambda value: str(value).strip().lower() in {"1", "1.0", "true", "yes", "y"}
        if pd.notna(value) else False
    )
    weekend_groups = df.assign(session_period=np.where(weekend_flag, "Weekend", "Weekday")).groupby(
        "session_period", observed=True
    )[TARGET].agg(["count", "sum", "mean"])
    return {
        "target_distribution": target_distribution(),
        "abandonment_by_device": categorical_charts["device_type"],
        "abandonment_by_product_category": categorical_charts["product_category"],
        "abandonment_by_visitor_type": categorical_charts["visitor_type"],
        "abandonment_by_traffic_source": categorical_charts["traffic_source"],
        "abandonment_by_month": monthly_rows,
        "abandonment_by_payment_method": categorical_charts["payment_method_selected"],
        "weekend_analysis": [
            {
                "name": name,
                "sessions": int(row["count"]),
                "completed_purchases": int(row["count"] - row["sum"]),
                "abandonment_rate": float(row["mean"]),
            }
            for name, row in weekend_groups.iterrows()
        ],
        "session_activity": {
            "single_page_sessions": int((page_count == 1).sum()),
            "single_page_rate": (
                float((page_count.loc[page_count.notna()] == 1).mean())
                if page_count.notna().any() else None
            ),
            "average_session_duration_sec": (
                float(session_duration.mean()) if session_duration.notna().any() else None
            ),
            "average_pages_viewed": float(page_count.mean()) if page_count.notna().any() else None,
        },
        "cart_value_distribution": [
            {"from": float(edges[index]), "to": float(edges[index + 1]), "count": int(count)}
            for index, count in enumerate(histogram)
        ],
        "synthetic_nudge_response_distribution": [
            {"name": str(name), "value": int(value)}
            for name, value in df["synthetic_nudge_response"].value_counts(dropna=False).items()
        ],
        "nudge_response_note": "Synthetic demonstration outcome only; not a measured marketing response.",
    }


def feature_analytics():
    df = get_dataset()
    numeric = df[NUMERIC_FEATURES].apply(pd.to_numeric, errors="coerce")
    correlations = numeric.assign(cart_abandoned=df[TARGET]).corr(numeric_only=True)
    features = []
    for column in NUMERIC_FEATURES:
        values = numeric[column].dropna()
        counts, edges = np.histogram(values, bins=10) if not values.empty else ([], [])
        features.append({
            "name": column,
            "kind": "numeric",
            "mean": float(values.mean()) if not values.empty else None,
            "median": float(values.median()) if not values.empty else None,
            "missing": int(df[column].isna().sum()),
            "distribution": [
                {"from": float(edges[index]), "to": float(edges[index + 1]), "count": int(count)}
                for index, count in enumerate(counts)
            ],
        })
    for column in CATEGORICAL_FEATURES:
        grouped = df.groupby(column, dropna=False, observed=True)[TARGET].agg(["count", "mean"])
        features.append({
            "name": column,
            "kind": "categorical",
            "values": int(df[column].nunique(dropna=True)),
            "missing": int(df[column].isna().sum()),
            "distribution": [
                {
                    "value": "Unknown" if pd.isna(value) else str(value),
                    "count": int(row["count"]),
                    "abandonment_rate": float(row["mean"]),
                }
                for value, row in grouped.iterrows()
            ],
        })
    return {
        "features": features,
        "correlations": {
            "labels": list(correlations.columns),
            "matrix": correlations.fillna(0).to_numpy().tolist(),
        },
        "segments": {
            field: _rate_rows(df, field)
            for field in ("state", "device_type", "product_category", "visitor_type", "traffic_source", "payment_method_selected")
        },
    }
