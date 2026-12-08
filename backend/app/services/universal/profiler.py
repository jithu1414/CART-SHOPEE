import re
from typing import Any

import numpy as np
import pandas as pd


def _safe_float(value: Any) -> float | None:
    if value is None:
        return None
    try:
        num = float(value)
        return None if (np.isnan(num) or np.isinf(num)) else round(num, 6)
    except (TypeError, ValueError):
        return None


def _is_datetime_series(series: pd.Series) -> bool:
    if pd.api.types.is_datetime64_any_dtype(series):
        return True
    if pd.api.types.is_numeric_dtype(series) or pd.api.types.is_bool_dtype(series):
        return False
    sample = series.dropna().astype(str).head(200)
    if sample.empty:
        return False
    # Avoid misclassifying pure numbers stored as strings
    if sample.str.fullmatch(r"-?\d+(\.\d+)?").mean() > 0.8:
        return False
    parsed = pd.to_datetime(sample, errors="coerce", format="mixed")
    return float(parsed.notna().mean()) >= 0.85


def _is_boolean_series(series: pd.Series) -> bool:
    if pd.api.types.is_bool_dtype(series):
        return True
    non_null = series.dropna()
    if non_null.empty:
        return False
    unique_lower = {str(v).strip().lower() for v in non_null.unique()[:20]}
    bool_tokens = {"0", "1", "0.0", "1.0", "true", "false", "yes", "no", "y", "n"}
    return 1 < len(unique_lower) <= 2 and unique_lower.issubset(bool_tokens)


def infer_domain_hints(columns: list[str], task_hint: str | None = None) -> dict[str, Any]:
    joined = " ".join(c.lower() for c in columns)
    if any(k in joined for k in ("fraud", "is_fraud", "chargeback", "anomaly", "suspicious")):
        return {"domain": "fraud_risk", "label": "Risk & Anomaly Analytics"}
    if any(k in joined for k in ("price", "sqft", "bedroom", "bathroom", "house", "property", "lotsize")):
        return {"domain": "housing_real_estate", "label": "Property & Valuation Analytics"}
    if any(k in joined for k in ("churn", "tenure", "retention", "subscriber", "contract", "monthlycharges")):
        return {"domain": "customer_churn", "label": "Customer Retention & Churn Analytics"}
    if any(k in joined for k in ("sales", "revenue", "profit", "orders", "quantity", "units_sold")):
        return {"domain": "sales_revenue", "label": "Sales & Revenue Intelligence"}
    if any(k in joined for k in ("cart", "checkout", "session", "abandon", "visitor")):
        return {"domain": "commerce_sessions", "label": "Session & Conversion Analytics"}
    if task_hint == "time_series":
        return {"domain": "time_series", "label": "Temporal & Forecasting Intelligence"}
    return {"domain": "general_tabular", "label": "Universal Dataset Intelligence"}


def _clean_col_key(name: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", name.lower()).strip("_")


def profile_dataframe(df: pd.DataFrame) -> dict[str, Any]:
    row_count = int(len(df))
    col_count = int(df.shape[1])
    duplicate_rows = int(df.duplicated().sum())
    total_missing = int(df.isna().sum().sum())
    total_cells = max(row_count * col_count, 1)

    numeric_columns: list[str] = []
    categorical_columns: list[str] = []
    datetime_columns: list[str] = []
    boolean_columns: list[str] = []
    identifier_candidates: list[str] = []
    constant_columns: list[str] = []
    high_cardinality_columns: list[str] = []
    columns_profile: list[dict[str, Any]] = []

    for col in df.columns:
        series = df[col]
        missing_count = int(series.isna().sum())
        missing_pct = round(missing_count / max(row_count, 1) * 100, 2)
        non_null = series.dropna()
        unique_count = int(non_null.nunique())
        unique_pct = round(unique_count / max(len(non_null), 1) * 100, 2) if len(non_null) else 0.0
        col_lower = _clean_col_key(str(col))
        looks_like_id_name = (
            col_lower == "id"
            or col_lower.endswith("_id")
            or col_lower.startswith("id_")
            or "uuid" in col_lower
            or "serial" in col_lower
        )

        # Role inference
        if _is_boolean_series(series):
            role = "boolean"
            boolean_columns.append(str(col))
        elif pd.api.types.is_numeric_dtype(series):
            is_monotonic_seq = (
                pd.api.types.is_integer_dtype(series)
                and unique_count == row_count
                and (looks_like_id_name or series.is_monotonic_increasing)
                and row_count >= 20
            )
            if is_monotonic_seq:
                role = "identifier_candidate"
                identifier_candidates.append(str(col))
            else:
                role = "numeric"
                numeric_columns.append(str(col))
        elif _is_datetime_series(series):
            role = "datetime"
            datetime_columns.append(str(col))
        else:
            if len(non_null) >= 20 and unique_count / max(len(non_null), 1) >= 0.92 and (looks_like_id_name or unique_count > 30):
                role = "identifier_candidate"
                identifier_candidates.append(str(col))
            elif unique_count > 100 and len(non_null) > 150 and unique_count / max(len(non_null), 1) > 0.7:
                role = "text"
                identifier_candidates.append(str(col))
            else:
                role = "categorical"
                categorical_columns.append(str(col))

        if unique_count <= 1:
            constant_columns.append(str(col))
        if role in {"categorical", "text", "identifier_candidate"} and unique_count > 30:
            high_cardinality_columns.append(str(col))

        col_info: dict[str, Any] = {
            "name": str(col),
            "dtype": str(series.dtype),
            "inferred_role": role,
            "missing_count": missing_count,
            "missing_pct": missing_pct,
            "unique_count": unique_count,
            "unique_pct": unique_pct,
            "sample_values": [str(v)[:60] for v in non_null.head(4).tolist()],
            "outliers_iqr_count": 0,
            "outliers_iqr_pct": 0.0,
            "stats": None,
            "top_values": None,
            "histogram": None,
        }

        if role == "numeric" and not non_null.empty:
            num = pd.to_numeric(non_null, errors="coerce").dropna()
            if not num.empty:
                q25 = float(num.quantile(0.25))
                q75 = float(num.quantile(0.75))
                iqr = q75 - q25
                if iqr > 0:
                    outliers = int(((num < (q25 - 1.5 * iqr)) | (num > (q75 + 1.5 * iqr))).sum())
                else:
                    outliers = 0
                col_info["outliers_iqr_count"] = outliers
                col_info["outliers_iqr_pct"] = round(outliers / max(len(num), 1) * 100, 2)
                col_info["stats"] = {
                    "min": _safe_float(num.min()),
                    "max": _safe_float(num.max()),
                    "mean": _safe_float(num.mean()),
                    "median": _safe_float(num.median()),
                    "std": _safe_float(num.std(ddof=1)) if len(num) > 1 else 0.0,
                    "q25": _safe_float(q25),
                    "q75": _safe_float(q75),
                    "skewness": _safe_float(num.skew()) if len(num) > 2 else 0.0,
                }
                if float(num.min()) < float(num.max()):
                    counts, edges = np.histogram(num, bins=min(10, max(3, unique_count)))
                    col_info["histogram"] = [
                        {
                            "range": f"{edges[i]:.2f}–{edges[i+1]:.2f}",
                            "from": round(float(edges[i]), 4),
                            "to": round(float(edges[i + 1]), 4),
                            "count": int(c),
                        }
                        for i, c in enumerate(counts)
                    ]
        elif role in {"categorical", "boolean", "text"} and not non_null.empty:
            vc = non_null.astype(str).value_counts().head(10)
            col_info["top_values"] = [
                {"value": str(k), "count": int(v), "share": round(int(v) / max(len(non_null), 1), 4)}
                for k, v in vc.items()
            ]
        elif role == "datetime" and not non_null.empty:
            dt = pd.to_datetime(non_null, errors="coerce", format="mixed").dropna()
            if not dt.empty:
                col_info["stats"] = {
                    "min": dt.min().isoformat(),
                    "max": dt.max().isoformat(),
                    "span_days": round((dt.max() - dt.min()).total_seconds() / 86400, 2),
                }

        columns_profile.append(col_info)

    # Numeric correlations
    corr_numeric_cols = [c for c in numeric_columns if df[c].nunique(dropna=True) > 1][:12]
    correlations: dict[str, Any] = {"labels": [], "matrix": [], "strong_pairs": []}
    if len(corr_numeric_cols) >= 2:
        corr_df = df[corr_numeric_cols].apply(pd.to_numeric, errors="coerce").corr().fillna(0.0)
        correlations["labels"] = [str(c) for c in corr_df.columns]
        correlations["matrix"] = [[round(float(x), 4) for x in row] for row in corr_df.to_numpy()]
        pairs = []
        cols_list = list(corr_df.columns)
        for i in range(len(cols_list)):
            for j in range(i + 1, len(cols_list)):
                val = float(corr_df.iloc[i, j])
                if abs(val) >= 0.25:
                    pairs.append({
                        "feature_a": str(cols_list[i]),
                        "feature_b": str(cols_list[j]),
                        "correlation": round(val, 4),
                    })
        pairs.sort(key=lambda p: abs(p["correlation"]), reverse=True)
        correlations["strong_pairs"] = pairs[:12]

    # Target-column candidates
    target_candidates = _rank_target_candidates(df, columns_profile, datetime_columns)
    domain_hints = infer_domain_hints([str(c) for c in df.columns])

    # Imbalance summary for top discrete candidate
    imbalance_summary = None
    top_clf_cand = next((c for c in target_candidates if "classification" in c["suitable_tasks"]), None)
    if top_clf_cand and top_clf_cand["column"] in df.columns:
        vc = df[top_clf_cand["column"]].dropna().astype(str).value_counts()
        if len(vc) >= 2 and vc.min() > 0:
            imbalance_summary = {
                "column": top_clf_cand["column"],
                "majority_class": str(vc.index[0]),
                "minority_class": str(vc.index[-1]),
                "imbalance_ratio": round(float(vc.iloc[0] / vc.iloc[-1]), 2),
                "distribution": [{"label": str(k), "count": int(v)} for k, v in vc.items()],
            }

    return {
        "row_count": row_count,
        "column_count": col_count,
        "duplicate_rows": duplicate_rows,
        "duplicate_pct": round(duplicate_rows / max(row_count, 1) * 100, 2),
        "total_missing_cells": total_missing,
        "missing_cell_pct": round(total_missing / total_cells * 100, 2),
        "numeric_columns": numeric_columns,
        "categorical_columns": categorical_columns,
        "datetime_columns": datetime_columns,
        "boolean_columns": boolean_columns,
        "identifier_candidates": identifier_candidates,
        "constant_columns": constant_columns,
        "high_cardinality_columns": high_cardinality_columns,
        "imbalance_summary": imbalance_summary,
        "columns": columns_profile,
        "correlations": correlations,
        "target_candidates": target_candidates,
        "domain_hints": domain_hints,
    }


def _rank_target_candidates(
    df: pd.DataFrame,
    columns_profile: list[dict[str, Any]],
    datetime_columns: list[str],
) -> list[dict[str, Any]]:
    candidates = []
    target_keywords = (
        "target", "label", "class", "churn", "abandoned", "fraud", "default",
        "outcome", "status", "price", "sales", "revenue", "amount", "value",
        "score", "demand", "forecast", "survived", "purchased",
    )
    n_rows = max(len(df), 1)
    last_col_name = str(df.columns[-1]) if len(df.columns) > 0 else ""
    for col_info in columns_profile:
        name = col_info["name"]
        role = col_info["inferred_role"]
        unique = col_info["unique_count"]
        missing_pct = col_info["missing_pct"]
        clean_name = _clean_col_key(name)
        name_tokens = set(clean_name.split("_"))

        if role in {"identifier_candidate", "datetime", "text"}:
            continue
        if unique <= 1 or missing_pct >= 50.0:
            continue

        suitable_for: list[str] = []
        score = 0.25
        reasons: list[str] = []

        if clean_name == "y" or any(k in name_tokens or k in clean_name for k in target_keywords):
            score += 0.35
            reasons.append("Column name matches common predictive target terminology.")
        if name == last_col_name:
            score += 0.06
            reasons.append("Positioned as the final column in the table.")

        if role == "boolean" or (role == "categorical" and 2 <= unique <= 20):
            suitable_for.append("classification")
            score += 0.2
            reasons.append(f"Discrete {unique}-class distribution fits classification.")
        elif role == "numeric":
            if 2 <= unique <= 12 and pd.api.types.is_integer_dtype(df[name].dropna()):
                suitable_for.append("classification")
                suitable_for.append("regression")
                score += 0.15
                reasons.append(f"Low-cardinality integer ({unique} values) fits classification or regression.")
            else:
                suitable_for.append("regression")
                score += 0.2
                reasons.append(f"Continuous numeric range ({unique} distinct values) fits regression.")
            if datetime_columns and n_rows >= 20:
                suitable_for.append("time_series")
                reasons.append("Numeric series paired with datetime column supports forecasting.")

        if role == "boolean" or (role == "numeric" and unique == 2):
            suitable_for.append("anomaly_detection")

        if suitable_for:
            candidates.append({
                "column": name,
                "inferred_role": role,
                "unique_count": unique,
                "missing_pct": missing_pct,
                "suitable_tasks": suitable_for,
                "confidence": round(min(score, 0.99), 2),
                "reason": " ".join(reasons) or "Valid non-constant column with acceptable missingness.",
            })

    candidates.sort(key=lambda c: c["confidence"], reverse=True)
    return candidates
