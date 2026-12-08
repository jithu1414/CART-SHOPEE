from typing import Any

import pandas as pd


ALL_TASKS = (
    "classification",
    "regression",
    "clustering",
    "time_series",
    "anomaly_detection",
)


def detect_tasks(
    df: pd.DataFrame,
    profile: dict[str, Any],
    target_column: str | None = None,
    datetime_column: str | None = None,
) -> dict[str, Any]:
    row_count = profile["row_count"]
    numeric_cols = profile["numeric_columns"]
    boolean_cols = profile["boolean_columns"]
    categorical_cols = profile["categorical_columns"]
    datetime_cols = profile["datetime_columns"]
    id_cols = set(profile["identifier_candidates"])
    candidates = profile["target_candidates"]

    usable_features = [
        c["name"]
        for c in profile["columns"]
        if c["inferred_role"] in {"numeric", "categorical", "boolean"}
        and c["name"] != target_column
        and c["name"] not in id_cols
        and c["unique_count"] > 1
    ]

    effective_dt = datetime_column or (datetime_cols[0] if datetime_cols else None)
    effective_target = target_column
    if effective_target is None and candidates:
        effective_target = candidates[0]["column"]

    target_info = next((c for c in profile["columns"] if c["name"] == effective_target), None)

    recommended: list[dict[str, Any]] = []
    unsuitable: list[dict[str, Any]] = []

    # 1. Classification check
    if target_info is None:
        unsuitable.append({
            "task": "classification",
            "reason": "No suitable discrete target column was selected or detected.",
        })
    else:
        role = target_info["inferred_role"]
        unique = target_info["unique_count"]
        min_class_count = 0
        if unique >= 2:
            vc = df[target_info["name"]].dropna().value_counts()
            min_class_count = int(vc.min()) if not vc.empty else 0
        if len(usable_features) < 1:
            unsuitable.append({"task": "classification", "reason": "At least 1 usable predictive feature is required."})
        elif role in {"datetime", "identifier_candidate", "text"}:
            unsuitable.append({"task": "classification", "reason": f"Target '{target_info['name']}' is {role}, not a discrete class label."})
        elif unique < 2:
            unsuitable.append({"task": "classification", "reason": f"Target '{target_info['name']}' has fewer than 2 distinct values."})
        elif unique > 20:
            unsuitable.append({"task": "classification", "reason": f"Target '{target_info['name']}' has {unique} distinct values (> 20), making it better suited for regression than classification."})
        elif min_class_count < 2:
            unsuitable.append({"task": "classification", "reason": f"Target '{target_info['name']}' has a class with fewer than 2 samples, preventing stratified evaluation."})
        else:
            conf = 0.9 if role == "boolean" or unique <= 10 else 0.72
            subtype = "binary_classification" if unique == 2 else "multiclass_classification"
            recommended.append({
                "task": "classification",
                "task_subtype": subtype,
                "confidence": conf,
                "target_column": target_info["name"],
                "why": f"Target '{target_info['name']}' has {unique} discrete classes ({subtype.replace('_', ' ')}) with {len(usable_features)} usable features and {row_count:,} rows.",
            })

    # 2. Regression check
    if target_info is None:
        unsuitable.append({
            "task": "regression",
            "reason": "No continuous numeric target column was selected or detected.",
        })
    else:
        role = target_info["inferred_role"]
        unique = target_info["unique_count"]
        if len(usable_features) < 1:
            unsuitable.append({"task": "regression", "reason": "At least 1 usable predictive feature is required."})
        elif role != "numeric":
            unsuitable.append({"task": "regression", "reason": f"Target '{target_info['name']}' is {role}; regression requires a numeric target."})
        elif unique <= 2:
            unsuitable.append({"task": "regression", "reason": f"Target '{target_info['name']}' is binary ({unique} values); classification is more appropriate."})
        else:
            conf = 0.88 if unique > 15 else 0.65
            recommended.append({
                "task": "regression",
                "confidence": conf,
                "target_column": target_info["name"],
                "why": f"Target '{target_info['name']}' is continuous numeric ({unique} distinct values) with {len(usable_features)} usable features.",
            })

    # 3. Time-series forecasting check
    if not datetime_cols and not datetime_column:
        unsuitable.append({
            "task": "time_series",
            "reason": "No parseable datetime column was detected in the dataset.",
        })
    elif effective_target is None or (target_info and target_info["inferred_role"] != "numeric"):
        numeric_targets = [c for c in numeric_cols if c not in id_cols]
        if not numeric_targets:
            unsuitable.append({"task": "time_series", "reason": "Time-series forecasting requires a numeric target series column."})
        else:
            ts_target = numeric_targets[0]
            if row_count < 20:
                unsuitable.append({"task": "time_series", "reason": f"Only {row_count} rows found; at least 20 sequential observations are needed."})
            else:
                recommended.append({
                    "task": "time_series",
                    "confidence": 0.78,
                    "target_column": ts_target,
                    "datetime_column": effective_dt,
                    "why": f"Datetime column '{effective_dt}' and numeric series '{ts_target}' span {row_count:,} observations.",
                })
    else:
        dt_series = pd.to_datetime(df[effective_dt], errors="coerce", format="mixed").dropna() if effective_dt in df.columns else pd.Series(dtype="datetime64[ns]")
        if len(dt_series) < 20:
            unsuitable.append({"task": "time_series", "reason": "Fewer than 20 valid timestamp rows are available for sequential forecasting."})
        else:
            # Higher confidence if few non-datetime features or temporal structure dominates
            conf = 0.92 if len(usable_features) <= 3 else 0.76
            recommended.append({
                "task": "time_series",
                "confidence": conf,
                "target_column": target_info["name"],
                "datetime_column": effective_dt,
                "why": f"Datetime column '{effective_dt}' with numeric target '{target_info['name']}' supports chronological forecasting.",
            })

    # 4. Clustering check
    clustering_features = [c for c in (numeric_cols + categorical_cols + boolean_cols) if c not in id_cols]
    if row_count < 15 or len(clustering_features) < 2:
        unsuitable.append({
            "task": "clustering",
            "reason": "Clustering requires at least 15 rows and 2 non-identifier features.",
        })
    else:
        conf = 0.82 if not target_column and not candidates else 0.58
        recommended.append({
            "task": "clustering",
            "confidence": conf,
            "target_column": None,
            "why": f"Unsupervised segmentation can group {row_count:,} records across {len(clustering_features)} features without needing labels.",
        })

    # 5. Anomaly detection check
    if row_count < 20 or len(numeric_cols + boolean_cols) < 1:
        unsuitable.append({
            "task": "anomaly_detection",
            "reason": "Anomaly detection requires at least 20 rows and 1 numeric or binary feature.",
        })
    else:
        has_outliers = any(c.get("outliers_iqr_pct", 0) > 1.0 for c in profile["columns"])
        conf = 0.74 if has_outliers else 0.55
        recommended.append({
            "task": "anomaly_detection",
            "confidence": conf,
            "target_column": target_info["name"] if (target_info and target_info["unique_count"] == 2) else None,
            "why": (
                f"Detects multivariate outliers across {len(clustering_features)} features"
                + (" (IQR outliers observed in numeric columns)." if has_outliers else ".")
            ),
        })

    recommended.sort(key=lambda item: item["confidence"], reverse=True)
    primary = recommended[0] if recommended else None

    # Require confirmation whenever multiple viable tasks exist or user hasn't explicitly chosen target
    requires_confirmation = target_column is None or len(recommended) > 1

    return {
        "recommended_tasks": recommended,
        "unsuitable_tasks": unsuitable,
        "suggested_task": primary["task"] if primary else None,
        "suggested_target": primary.get("target_column") if primary else None,
        "suggested_datetime": primary.get("datetime_column") if primary else effective_dt,
        "requires_user_confirmation": requires_confirmation,
        "usable_feature_count": len(usable_features),
        "excluded_id_candidates": list(id_cols),
    }
