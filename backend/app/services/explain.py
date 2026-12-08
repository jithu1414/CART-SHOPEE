import numpy as np
import pandas as pd

from app.services.data import CATEGORICAL_FEATURES, FEATURES, get_dataset
from app.services.training import _catboost_frame, _normalize_features, load_model

SHAP_SAMPLE_SIZE = 400
SEED = 42


def _positive_class_values(values):
    if isinstance(values, list):
        values = values[-1]
    array = np.asarray(values)
    if array.ndim == 3:
        array = array[:, :, -1]
    if array.ndim == 1:
        array = array.reshape(1, -1)
    return array


def _values(model_name, bundle, frame):
    import shap

    estimator = bundle["estimator"]
    if model_name == "catboost":
        from catboost import Pool

        model_frame = _catboost_frame(frame)
        shap_values = estimator.get_feature_importance(
            Pool(model_frame, cat_features=CATEGORICAL_FEATURES),
            type="ShapValues",
        )
        return np.asarray(shap_values)[:, :-1], FEATURES
    transformed = bundle["preprocessor"].transform(_normalize_features(frame))
    names = bundle["preprocessor"].get_feature_names_out().tolist()
    if model_name == "xgboost":
        explainer = shap.TreeExplainer(estimator)
        values = explainer.shap_values(transformed, check_additivity=False)
        return _positive_class_values(values), names
    raise ValueError("Individual SHAP values are supported for XGBoost and CatBoost. AdaBoost exposes native feature importance only.")


def explain(model_name, feature_values):
    bundle, _ = load_model(model_name)
    frame = pd.DataFrame([feature_values], columns=FEATURES)
    contributions, names = _values(model_name, bundle, frame)
    ranked = sorted(
        [
            {"feature": str(name).replace("numeric__", "").replace("categorical__", ""),
             "contribution": float(value)}
            for name, value in zip(names, contributions[0])
        ],
        key=lambda item: abs(item["contribution"]),
        reverse=True,
    )[:10]
    return {
        "available": True,
        "method": "TreeSHAP",
        "message": (
            "Positive contributions push the score toward cart abandonment; negative contributions push it "
            "toward purchase completion. Contributions are model-score units, not causal effects."
        ),
        "contributions": ranked,
    }


def explain_global(model_name):
    bundle, _ = load_model(model_name)
    if model_name == "adaboost":
        from app.services.training import global_importance

        return {
            "model": model_name,
            "method": "weighted absolute LogisticRegression coefficients (not SHAP)",
            "available": False,
            "message": "SHAP is not available for this AdaBoost artifact; weighted coefficient importance is exposed instead.",
            "features": global_importance(model_name),
        }
    dataset = get_dataset()
    frame = dataset[FEATURES].sample(
        n=min(SHAP_SAMPLE_SIZE, len(dataset)),
        random_state=SEED,
    )
    values, names = _values(model_name, bundle, frame)
    scores = np.mean(np.abs(values), axis=0)
    grouped = {}
    for name, score in zip(names, scores):
        feature = str(name).replace("numeric__", "").replace("categorical__", "")
        grouped[feature] = grouped.get(feature, 0.0) + float(score)
    ordered = sorted(
        [{"feature": feature, "mean_absolute_shap": score} for feature, score in grouped.items()],
        key=lambda item: item["mean_absolute_shap"],
        reverse=True,
    )
    return {
        "model": model_name,
        "method": "TreeSHAP",
        "available": True,
        "sample_size": len(frame),
        "target": "cart_abandoned",
        "dataset_type": "synthetic",
        "warning": "SHAP describes model associations and does not establish causation.",
        "features": ordered[:20],
    }
