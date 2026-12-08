from typing import Any

import numpy as np
import pandas as pd


TREE_ALGOS = {
    "decision_tree",
    "random_forest",
    "gradient_boosting",
    "xgboost",
    "catboost",
    "decision_tree_regressor",
    "random_forest_regressor",
    "xgboost_regressor",
    "catboost_regressor",
}
LINEAR_ALGOS = {"logistic_regression", "linear_regression"}


def _clean_feature_name(encoded_name: str, raw_features: list[str]) -> str:
    clean = str(encoded_name).replace("numeric__", "").replace("categorical__", "")
    for candidate in sorted(raw_features, key=len, reverse=True):
        if clean == candidate or clean.startswith(f"{candidate}_"):
            return candidate
    return clean.split("__")[0] if "__" in clean else clean


def _extract_shap_matrix(bundle: dict[str, Any], x_transformed: np.ndarray) -> tuple[np.ndarray | None, str]:
    algo = bundle.get("algorithm", "")
    estimator = bundle.get("estimator")
    if estimator is None or x_transformed.shape[0] == 0:
        return None, "unavailable"

    try:
        import shap

        if algo in TREE_ALGOS:
            # Multiclass sklearn gradient boosting has known TreeExplainer limitations
            if algo == "gradient_boosting" and len(bundle.get("classes", [])) > 2:
                return None, "coefficient_or_tree_importance"
            explainer = shap.TreeExplainer(estimator)
            vals = explainer.shap_values(x_transformed, check_additivity=False)
            if isinstance(vals, list):
                arr = np.asarray(vals[-1], dtype=float)
            else:
                arr = np.asarray(vals, dtype=float)
                if arr.ndim == 3:
                    arr = arr[:, :, -1]
            if arr.ndim == 1:
                arr = arr.reshape(1, -1)
            return arr, "TreeSHAP"

        if algo in LINEAR_ALGOS and hasattr(estimator, "coef_"):
            coef = np.asarray(estimator.coef_, dtype=float)
            if coef.ndim == 2:
                coef = coef[-1] if coef.shape[0] > 1 else coef[0]
            # Exact linear SHAP under feature independence on centered transformed inputs: coef * (x - mean)
            mean_vec = np.mean(x_transformed, axis=0, keepdims=True)
            arr = (x_transformed - mean_vec) * coef.reshape(1, -1)
            return arr, "LinearSHAP"
    except Exception:
        return None, "unavailable"

    return None, "native_importance_only"


def compute_global_explainability(
    bundle: dict[str, Any],
    x_sample_norm: pd.DataFrame,
    raw_features: list[str],
    fallback_importance: list[dict[str, Any]],
) -> dict[str, Any]:
    if len(x_sample_norm) == 0:
        return {
            "available": False,
            "method": "unavailable",
            "global_shap": [],
            "dependence": [],
            "note": "No evaluation samples available for SHAP computation.",
        }

    sample = x_sample_norm.iloc[: min(250, len(x_sample_norm))].copy()
    x_t = bundle["preprocessor"].transform(sample)
    if hasattr(x_t, "toarray"):
        x_t = x_t.toarray()
    shap_mat, method = _extract_shap_matrix(bundle, np.asarray(x_t, dtype=float))

    if shap_mat is None:
        return {
            "available": False,
            "method": method,
            "global_shap": [
                {"feature": item["feature"], "mean_abs_shap": item["importance"]}
                for item in fallback_importance[:15]
            ],
            "dependence": [],
            "note": (
                f"SHAP is not supported for '{bundle.get('algorithm')}'; native feature importance is reported instead. "
                "Importance measures association with model output, not causation."
            ),
        }

    enc_names = bundle["preprocessor"].get_feature_names_out().tolist()
    mean_abs = np.mean(np.abs(shap_mat), axis=0)
    grouped_abs: dict[str, float] = {}
    grouped_cols: dict[str, list[int]] = {}
    for idx, (enc_name, val) in enumerate(zip(enc_names, mean_abs)):
        raw = _clean_feature_name(enc_name, raw_features)
        grouped_abs[raw] = grouped_abs.get(raw, 0.0) + float(val)
        grouped_cols.setdefault(raw, []).append(idx)

    ranked = sorted(
        [{"feature": k, "mean_abs_shap": round(v, 5)} for k, v in grouped_abs.items()],
        key=lambda item: item["mean_abs_shap"],
        reverse=True,
    )

    # Dependence plots for top 4 numeric/raw features
    dependence: list[dict[str, Any]] = []
    numeric_set = set(bundle.get("numeric_cols", []))
    for item in ranked[:6]:
        feat = item["feature"]
        if feat not in numeric_set or feat not in sample.columns:
            continue
        col_indices = grouped_cols.get(feat, [])
        if not col_indices:
            continue
        feat_shap = np.sum(shap_mat[:, col_indices], axis=1)
        feat_vals = pd.to_numeric(sample[feat], errors="coerce")
        pts = []
        for fv, sv in zip(feat_vals, feat_shap):
            if pd.notna(fv) and np.isfinite(sv):
                pts.append({"x": round(float(fv), 4), "shap": round(float(sv), 5)})
        if pts:
            dependence.append({"feature": feat, "points": pts[:120]})
        if len(dependence) >= 4:
            break

    return {
        "available": True,
        "method": method,
        "sample_size": int(len(sample)),
        "global_shap": ranked[:15],
        "dependence": dependence,
        "note": (
            f"{method} computed across {len(sample)} holdout/sample rows. "
            "SHAP attributions reflect how the trained model uses features and do not prove causal relationships."
        ),
    }


def compute_local_explanation(
    bundle: dict[str, Any],
    x_single_norm: pd.DataFrame,
    raw_features: list[str],
) -> dict[str, Any]:
    x_t = bundle["preprocessor"].transform(x_single_norm)
    if hasattr(x_t, "toarray"):
        x_t = x_t.toarray()
    shap_mat, method = _extract_shap_matrix(bundle, np.asarray(x_t, dtype=float))
    if shap_mat is None:
        return {"available": False, "method": method, "contributions": []}

    enc_names = bundle["preprocessor"].get_feature_names_out().tolist()
    grouped: dict[str, float] = {}
    for enc_name, val in zip(enc_names, shap_mat[0]):
        raw = _clean_feature_name(enc_name, raw_features)
        grouped[raw] = grouped.get(raw, 0.0) + float(val)

    contributions = sorted(
        [{"feature": k, "contribution": round(v, 5)} for k, v in grouped.items()],
        key=lambda item: abs(item["contribution"]),
        reverse=True,
    )[:8]

    return {
        "available": True,
        "method": method,
        "contributions": contributions,
    }
