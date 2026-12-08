import hashlib
import json
import time
from functools import lru_cache

import joblib
import numpy as np
import optuna
import pandas as pd
from sklearn.calibration import calibration_curve
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import AdaBoostClassifier
from sklearn.impute import SimpleImputer
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    log_loss,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from xgboost import XGBClassifier

from app.core.config import ARTIFACT_DIR, DATA_PATH
from app.services.data import CATEGORICAL_FEATURES, FEATURES, NUMERIC_FEATURES, TARGET, get_dataset
from app.services.model_registry import validate_model_name

SEED = 42
DEFAULT_NUDGE_COST = 30.0
DEFAULT_ORDER_MARGIN = 80.0
DEFAULT_RECOVERY_RATE = 0.1


def _preprocessor():
    return ColumnTransformer([
        ("numeric", Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]), NUMERIC_FEATURES),
        ("categorical", Pipeline([
            ("imputer", SimpleImputer(strategy="constant", fill_value="__missing__")),
            ("onehot", OneHotEncoder(handle_unknown="ignore")),
        ]), CATEGORICAL_FEATURES),
    ])


def _normalize_features(frame):
    normalized = frame[FEATURES].copy()
    binary_features = {"coupon_used", "stock_available", "is_weekend"}
    for column in CATEGORICAL_FEATURES:
        if column in binary_features:
            normalized[column] = normalized[column].map(_normalize_binary_category)
        else:
            normalized[column] = normalized[column].map(
                lambda value: "__missing__" if pd.isna(value) else str(value).strip().lower()
            )
    return normalized


def _normalize_binary_category(value):
    if pd.isna(value):
        return "__missing__"
    normalized = str(value).strip().lower()
    if normalized in {"1", "1.0", "true", "yes", "y"}:
        return "1"
    if normalized in {"0", "0.0", "false", "no", "n"}:
        return "0"
    return normalized


def chronological_splits(frame):
    usable = frame.loc[frame["session_timestamp"].notna()].copy()
    usable = usable.drop_duplicates(subset=["session_id"], keep="first")
    usable = usable.sort_values(["session_timestamp", "session_id"], kind="stable").reset_index(drop=True)
    if len(usable) < 20:
        raise ValueError("At least 20 sessions with valid timestamps are required for chronological evaluation.")

    train_end = int(len(usable) * 0.70)
    validation_end = int(len(usable) * 0.85)
    train = usable.iloc[:train_end].copy()
    validation = usable.iloc[train_end:validation_end].copy()
    test = usable.iloc[validation_end:].copy()

    train_customers = set(train["customer_id"].dropna().astype(str))
    validation = validation.loc[~validation["customer_id"].astype(str).isin(train_customers)].copy()
    validation_customers = set(validation["customer_id"].dropna().astype(str))
    test = test.loc[
        ~test["customer_id"].astype(str).isin(train_customers | validation_customers)
    ].copy()

    validation = validation.reset_index(drop=True)
    tune_end = len(validation) // 3
    calibration_end = (len(validation) * 2) // 3
    tune_validation = validation.iloc[:tune_end].copy()
    calibration = validation.iloc[tune_end:calibration_end].copy()
    threshold_validation = validation.iloc[calibration_end:].copy()
    tune_customers = set(tune_validation["customer_id"].dropna().astype(str))
    calibration = calibration.loc[~calibration["customer_id"].astype(str).isin(tune_customers)].copy()
    calibration_customers = set(calibration["customer_id"].dropna().astype(str))
    threshold_validation = threshold_validation.loc[
        ~threshold_validation["customer_id"].astype(str).isin(tune_customers | calibration_customers)
    ].copy()

    partitions = {
        "train": train,
        "tuning_validation": tune_validation,
        "calibration_validation": calibration,
        "threshold_validation": threshold_validation,
        "test": test,
    }
    if any(part.empty for part in partitions.values()):
        raise ValueError("Chronological split is too small after purging repeated customers.")
    for name, part in partitions.items():
        if part[TARGET].nunique() != 2:
            raise ValueError(f"{name} split must contain both cart_abandoned classes.")
    customer_sets = {
        name: set(part["customer_id"].dropna().astype(str)) for name, part in partitions.items()
    }
    names = list(partitions)
    for index, name in enumerate(names):
        for later_name in names[index + 1:]:
            if customer_sets[name] & customer_sets[later_name]:
                raise ValueError("Repeated customer IDs crossed chronological split boundaries.")
    return partitions, {
        "strategy": "chronological 70/15/15 by session_timestamp; repeated customer IDs purged from later partitions",
        "rows_before_customer_purge": {
            "train": int(train_end),
            "validation": int(validation_end - train_end),
            "test": int(len(usable) - validation_end),
        },
        "rows_after_customer_purge": {
            name: int(len(part)) for name, part in partitions.items()
        },
        "customer_overlap_purged": int(len(usable) - sum(len(part) for part in partitions.values())),
    }


def _catboost_frame(frame):
    return _normalize_features(frame)


def _new_estimator(name, params, scale_pos_weight):
    if name == "adaboost":
        return AdaBoostClassifier(
            estimator=LogisticRegression(
                C=params["C"],
                class_weight="balanced",
                max_iter=1000,
                solver="lbfgs",
                random_state=SEED,
            ),
            n_estimators=params["n_estimators"],
            learning_rate=params["learning_rate"],
            random_state=SEED,
        )
    if name == "xgboost":
        return XGBClassifier(
            n_estimators=params["n_estimators"],
            max_depth=params["max_depth"],
            learning_rate=params["learning_rate"],
            min_child_weight=params["min_child_weight"],
            subsample=params["subsample"],
            colsample_bytree=params["colsample_bytree"],
            reg_lambda=params["reg_lambda"],
            scale_pos_weight=scale_pos_weight,
            eval_metric="logloss",
            tree_method="hist",
            random_state=SEED,
            n_jobs=4,
            early_stopping_rounds=40,
        )
    from catboost import CatBoostClassifier

    return CatBoostClassifier(
        iterations=params["iterations"],
        depth=params["depth"],
        learning_rate=params["learning_rate"],
        l2_leaf_reg=params["l2_leaf_reg"],
        auto_class_weights="Balanced",
        boosting_type="Ordered",
        cat_features=CATEGORICAL_FEATURES,
        random_seed=SEED,
        thread_count=4,
        verbose=False,
        allow_writing_files=False,
    )


def _fit_bundle(name, params, x_train, y_train, scale_pos_weight, validation=None):
    x_train = _normalize_features(x_train)
    if name == "catboost":
        estimator = _new_estimator(name, params, scale_pos_weight)
        fit_options = {"verbose": False}
        if validation is not None:
            x_validation, y_validation = validation
            fit_options["eval_set"] = (_catboost_frame(x_validation), y_validation)
            fit_options["early_stopping_rounds"] = 40
        estimator.fit(_catboost_frame(x_train), y_train, **fit_options)
        return {"estimator": estimator, "preprocessor": None, "features": FEATURES}

    preprocessor = _preprocessor()
    transformed_train = preprocessor.fit_transform(x_train, y_train)
    estimator = _new_estimator(name, params, scale_pos_weight)
    fit_options = {}
    if validation is not None and name == "xgboost":
        x_validation, y_validation = validation
        fit_options["eval_set"] = [(preprocessor.transform(x_validation), y_validation)]
        fit_options["verbose"] = False
    estimator.fit(transformed_train, y_train, **fit_options)
    return {"estimator": estimator, "preprocessor": preprocessor, "features": FEATURES}


def _predict_raw(bundle, frame):
    frame = _normalize_features(frame)
    if bundle["preprocessor"] is None:
        values = frame
    else:
        values = bundle["preprocessor"].transform(frame)
    return bundle["estimator"].predict_proba(values)[:, 1]


def _suggest_params(trial, name):
    if name == "adaboost":
        return {
            "n_estimators": trial.suggest_int("n_estimators", 80, 320, step=40),
            "learning_rate": trial.suggest_float("learning_rate", 0.03, 1.0, log=True),
            "C": trial.suggest_float("C", 0.01, 10.0, log=True),
        }
    if name == "xgboost":
        return {
            "n_estimators": trial.suggest_int("n_estimators", 120, 420, step=60),
            "learning_rate": trial.suggest_float("learning_rate", 0.02, 0.2, log=True),
            "max_depth": trial.suggest_int("max_depth", 3, 8),
            "min_child_weight": trial.suggest_float("min_child_weight", 1, 10),
            "subsample": trial.suggest_float("subsample", 0.7, 1.0),
            "colsample_bytree": trial.suggest_float("colsample_bytree", 0.7, 1.0),
            "reg_lambda": trial.suggest_float("reg_lambda", 0.1, 10, log=True),
        }
    return {
        "iterations": trial.suggest_int("iterations", 150, 450, step=50),
        "learning_rate": trial.suggest_float("learning_rate", 0.02, 0.2, log=True),
        "depth": trial.suggest_int("depth", 4, 8),
        "l2_leaf_reg": trial.suggest_float("l2_leaf_reg", 1, 10, log=True),
    }


def _calibrator_options(raw_probability, labels):
    raw_probability = np.clip(raw_probability, 1e-6, 1 - 1e-6)
    logits = np.log(raw_probability / (1 - raw_probability))
    platt = LogisticRegression(random_state=SEED).fit(logits.reshape(-1, 1), labels)
    isotonic = IsotonicRegression(out_of_bounds="clip").fit(raw_probability, labels)
    options = [
        ("platt", platt, platt.predict_proba(logits.reshape(-1, 1))[:, 1]),
        ("isotonic", isotonic, isotonic.predict(raw_probability)),
    ]
    name, estimator, calibrated = min(
        options, key=lambda option: brier_score_loss(labels, np.clip(option[2], 1e-6, 1 - 1e-6))
    )
    return {"method": name, "estimator": estimator}, np.clip(calibrated, 1e-6, 1 - 1e-6)


def _apply_calibrator(calibrator, probabilities):
    probabilities = np.clip(probabilities, 1e-6, 1 - 1e-6)
    if calibrator["method"] == "isotonic":
        return np.clip(calibrator["estimator"].predict(probabilities), 1e-6, 1 - 1e-6)
    logits = np.log(probabilities / (1 - probabilities))
    return np.clip(calibrator["estimator"].predict_proba(logits.reshape(-1, 1))[:, 1], 1e-6, 1 - 1e-6)


def _business_profit(labels, probabilities, threshold, recovery_rate, nudge_cost, order_margin):
    targeted = probabilities >= threshold
    true_positive = int(np.sum(targeted & (labels == 1)))
    false_positive = int(np.sum(targeted & (labels == 0)))
    profit = true_positive * (order_margin * recovery_rate - nudge_cost) - false_positive * nudge_cost
    return true_positive, false_positive, float(profit)


def _best_classification_threshold(labels, probabilities):
    candidates = np.unique(np.concatenate(([0.0, 1.0], probabilities)))
    return max(
        candidates,
        key=lambda threshold: (
            balanced_accuracy_score(labels, probabilities >= threshold),
            float(threshold),
        ),
    )


def _metrics(labels, probabilities, threshold, elapsed, latency_ms, calibrator_method):
    predictions = probabilities >= threshold
    tn, fp, fn, tp = confusion_matrix(labels, predictions, labels=[0, 1]).ravel()
    fraction_positive, mean_predicted = calibration_curve(labels, probabilities, n_bins=10, strategy="quantile")
    return {
        "accuracy": float(accuracy_score(labels, predictions)),
        "precision": float(precision_score(labels, predictions, zero_division=0)),
        "recall": float(recall_score(labels, predictions, zero_division=0)),
        "f1_score": float(f1_score(labels, predictions, zero_division=0)),
        "roc_auc": float(roc_auc_score(labels, probabilities)),
        "pr_auc": float(average_precision_score(labels, probabilities)),
        "log_loss": float(log_loss(labels, probabilities, labels=[0, 1])),
        "brier_score": float(brier_score_loss(labels, probabilities)),
        "confusion_matrix": {"true_negative": int(tn), "false_positive": int(fp), "false_negative": int(fn), "true_positive": int(tp)},
        "training_time_seconds": round(float(elapsed), 2),
        "inference_latency_ms": round(float(latency_ms), 4),
        "threshold": float(threshold),
        "calibration": calibrator_method,
        "calibration_curve": [
            {"mean_predicted_value": float(predicted), "fraction_of_positives": float(observed)}
            for predicted, observed in zip(mean_predicted, fraction_positive)
        ],
    }


def _drift_baseline(frame):
    baseline = {"numeric": {}, "categorical": {}}
    for column in NUMERIC_FEATURES:
        values = pd.to_numeric(frame[column], errors="coerce")
        observed = values.dropna().to_numpy(dtype=float)
        quantiles = np.unique(np.quantile(observed, np.linspace(0, 1, 11)))
        if len(quantiles) < 2:
            center = float(observed[0]) if len(observed) else 0.0
            quantiles = np.array([center - 1e-9, center + 1e-9])
        edges = np.concatenate(([-np.inf], quantiles[1:-1], [np.inf]))
        counts, _ = np.histogram(observed, bins=edges)
        baseline["numeric"][column] = {
            "edges": edges.tolist(),
            "proportions": (counts / max(int(counts.sum()), 1)).tolist()
                + [float(values.isna().mean())],
        }
    for column in CATEGORICAL_FEATURES:
        values = frame[column].fillna("__missing__").astype(str)
        frequencies = values.value_counts(normalize=True)
        frequent = frequencies.head(20)
        baseline["categorical"][column] = {
            "categories": list(frequent.index),
            "proportions": frequent.tolist()
                + [max(0.0, 1 - float(frequent.sum()))],
        }
    return baseline


def _population_stability_index(expected, actual):
    expected = np.asarray(expected, dtype=float)
    actual = np.asarray(actual, dtype=float)
    epsilon = 1e-6
    expected = np.clip(expected, epsilon, None)
    actual = np.clip(actual, epsilon, None)
    expected /= expected.sum()
    actual /= actual.sum()
    return float(np.sum((actual - expected) * np.log(actual / expected)))


def _calculate_drift(baseline, feature_rows):
    if len(feature_rows) < 30:
        return {
            "available": False,
            "sample_size": len(feature_rows),
            "reason": "At least 30 persisted simulator inputs are required for an exploratory PSI estimate.",
            "features": [],
        }
    frame = pd.DataFrame(feature_rows)
    output = []
    for column, reference in baseline["numeric"].items():
        values = pd.to_numeric(frame.get(column), errors="coerce")
        edges = np.asarray(reference["edges"], dtype=float)
        valid = values.dropna().to_numpy(dtype=float)
        counts, _ = np.histogram(valid, bins=edges)
        observed = (counts / max(len(frame), 1)).tolist() + [float(values.isna().mean())]
        psi = _population_stability_index(reference["proportions"], observed)
        output.append({"feature": column, "psi": psi, "status": "significant" if psi >= 0.2 else "watch" if psi >= 0.1 else "stable"})
    for column, reference in baseline["categorical"].items():
        values = frame.get(column, pd.Series(dtype=str)).fillna("__missing__").astype(str)
        categories = reference["categories"]
        counts = values.value_counts()
        observed = [float(counts.get(category, 0)) / len(frame) for category in categories]
        other = 1 - sum(observed)
        observed.append(max(other, 0.0))
        psi = _population_stability_index(reference["proportions"], observed)
        output.append({"feature": column, "psi": psi, "status": "significant" if psi >= 0.2 else "watch" if psi >= 0.1 else "stable"})
    return {
        "available": True,
        "sample_size": len(feature_rows),
        "thresholds": {"watch": 0.1, "significant": 0.2},
        "features": sorted(output, key=lambda row: row["psi"], reverse=True),
    }


@lru_cache(maxsize=4)
def _fingerprint(path, modified_ns, size):
    digest = hashlib.sha256()
    with open(path, "rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def train_models(tuning_trials=3):
    try:
        import catboost

        catboost.CatBoostClassifier
    except ImportError as exc:
        raise RuntimeError("CatBoost is required for the three-model comparison. Install backend requirements.") from exc

    source = get_dataset()
    splits, split_report = chronological_splits(source)
    train = splits["train"]
    x_train, y_train = train[FEATURES], train[TARGET].to_numpy(dtype=int)
    x_tune, y_tune = splits["tuning_validation"][FEATURES], splits["tuning_validation"][TARGET].to_numpy(dtype=int)
    x_cal, y_cal = splits["calibration_validation"][FEATURES], splits["calibration_validation"][TARGET].to_numpy(dtype=int)
    x_threshold = splits["threshold_validation"][FEATURES]
    y_threshold = splits["threshold_validation"][TARGET].to_numpy(dtype=int)
    x_test, y_test = splits["test"][FEATURES], splits["test"][TARGET].to_numpy(dtype=int)
    scale_pos_weight = float(np.sum(y_train == 0) / max(np.sum(y_train == 1), 1))
    ARTIFACT_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(_drift_baseline(x_train), ARTIFACT_DIR / "drift_baseline.joblib")
    results = []
    best_parameters = {}
    studies = {}

    for name in ("adaboost", "xgboost", "catboost"):
        started = time.perf_counter()
        study = optuna.create_study(
            direction="maximize",
            sampler=optuna.samplers.TPESampler(seed=SEED),
            study_name=f"cartsense-{name}",
        )

        def objective(trial):
            params = _suggest_params(trial, name)
            try:
                bundle = _fit_bundle(name, params, x_train, y_train, scale_pos_weight, (x_tune, y_tune))
                return float(average_precision_score(y_tune, _predict_raw(bundle, x_tune)))
            except ValueError as exc:
                if name == "adaboost" and "worse than random" in str(exc):
                    raise optuna.TrialPruned("AdaBoost base estimator was worse than random") from exc
                raise

        study.optimize(objective, n_trials=tuning_trials, show_progress_bar=False)
        params = dict(study.best_params)
        best_parameters[name] = params
        studies[name] = [
            {"trial": trial.number, "value": trial.value, "state": trial.state.name}
            for trial in study.trials
        ]
        bundle = _fit_bundle(name, params, x_train, y_train, scale_pos_weight, (x_tune, y_tune))

        calibration_raw = _predict_raw(bundle, x_cal)
        calibrator, calibrated_validation = _calibrator_options(calibration_raw, y_cal)
        threshold_raw = _apply_calibrator(calibrator, _predict_raw(bundle, x_threshold))
        threshold = _best_classification_threshold(y_threshold, threshold_raw)
        test_raw = _predict_raw(bundle, x_test)
        test_probabilities = _apply_calibrator(calibrator, test_raw)
        latency_sample = x_test.iloc[:min(1000, len(x_test))]
        latency_start = time.perf_counter()
        for _ in range(3):
            _predict_raw(bundle, latency_sample)
        latency_ms = (time.perf_counter() - latency_start) * 1000 / (3 * len(latency_sample))
        elapsed = time.perf_counter() - started

        model_path = ARTIFACT_DIR / f"{name}.joblib"
        calibrator_path = ARTIFACT_DIR / f"{name}_calibration.joblib"
        joblib.dump(bundle, model_path)
        joblib.dump(calibrator, calibrator_path)
        metrics = _metrics(
            y_test, test_probabilities, threshold, elapsed, latency_ms, calibrator["method"]
        )
        metrics.update({
            "artifact_size_bytes": model_path.stat().st_size,
            "test_sessions": int(len(y_test)),
            "uncalibrated_brier_score": float(brier_score_loss(y_cal, calibration_raw)),
            "calibrated_brier_score": float(brier_score_loss(y_cal, calibrated_validation)),
            "uncalibrated_log_loss": float(log_loss(y_cal, np.clip(calibration_raw, 1e-6, 1 - 1e-6), labels=[0, 1])),
            "calibrated_log_loss": float(log_loss(y_cal, calibrated_validation, labels=[0, 1])),
        })
        joblib.dump(
            {"y": y_test, "probabilities": test_probabilities},
            ARTIFACT_DIR / f"{name}_test.joblib",
        )
        joblib.dump(
            {"y": y_threshold, "probabilities": threshold_raw},
            ARTIFACT_DIR / f"{name}_validation.joblib",
        )
        results.append({
            "name": name,
            "metrics": metrics,
            "validation_pr_auc": float(average_precision_score(y_tune, _predict_raw(bundle, x_tune))),
        })

    selected = max(results, key=lambda result: result["validation_pr_auc"])
    stat = DATA_PATH.stat()
    manifest = {
        "trained_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "dataset_name": DATA_PATH.name,
        "dataset_sha256": _fingerprint(str(DATA_PATH), stat.st_mtime_ns, stat.st_size),
        "dataset_is_synthetic": True,
        "target": TARGET,
        "feature_names": FEATURES,
        "excluded_features": sorted({"session_id", "customer_id", "pincode", "session_timestamp",
                                      "purchase_completed", "synthetic_nudge_response", TARGET}),
        "rows_after_deduplication": int(len(source.drop_duplicates(subset=["session_id"]))),
        "split": split_report,
        "selected_model": selected["name"],
        "selection_basis": "validation PR-AUC on a separate chronological tuning subset",
        "threshold_selection": {
            "objective": "balanced accuracy on the independent chronological threshold-validation subset",
            "evaluation_split": "threshold_validation",
        },
        "best_parameters": best_parameters,
        "optimization_history": studies,
        "results": results,
    }
    (ARTIFACT_DIR / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest


def load_model(name):
    validate_model_name(name)
    path = ARTIFACT_DIR / f"{name}.joblib"
    calibration_path = ARTIFACT_DIR / f"{name}_calibration.joblib"
    if not path.exists() or not calibration_path.exists():
        raise FileNotFoundError("Synthetic-cart models are not trained. Provide the 100K CSV and train models first.")
    if not available_models()["trained"]:
        raise FileNotFoundError("Model artifacts do not match the currently configured synthetic-cart dataset.")
    return joblib.load(path), joblib.load(calibration_path)


def predict_probability(name, features):
    bundle, calibration = load_model(name)
    frame = pd.DataFrame([features], columns=FEATURES)
    raw = _predict_raw(bundle, frame)
    return float(_apply_calibrator(calibration, raw)[0])


def available_models():
    path = ARTIFACT_DIR / "manifest.json"
    if not path.exists():
        return {"trained": False, "dataset_available": DATA_PATH.is_file(), "selected_model": None, "models": []}
    manifest = json.loads(path.read_text(encoding="utf-8"))
    if not DATA_PATH.is_file():
        return {"trained": False, "dataset_available": False, "selected_model": None, "models": []}
    stat = DATA_PATH.stat()
    fingerprint = _fingerprint(str(DATA_PATH), stat.st_mtime_ns, stat.st_size)
    matches = (
        manifest.get("dataset_name") == DATA_PATH.name
        and manifest.get("target") == TARGET
        and manifest.get("dataset_sha256") == fingerprint
        and all((ARTIFACT_DIR / f"{name}.joblib").is_file() for name in ("adaboost", "xgboost", "catboost"))
    )
    if not matches:
        return {
            "trained": False,
            "dataset_available": True,
            "selected_model": None,
            "models": [],
            "message": "Available model artifacts were trained on a different dataset and are not used.",
        }
    return {
        "trained": True,
        "dataset_available": True,
        "dataset_is_synthetic": True,
        "selected_model": manifest["selected_model"],
        "models": manifest["results"],
        "split": manifest["split"],
        "trained_at": manifest["trained_at"],
        "best_parameters": manifest["best_parameters"],
        "optimization_history": manifest["optimization_history"],
    }


def threshold_sweep(name, recovery_rate, nudge_cost=DEFAULT_NUDGE_COST, order_margin=DEFAULT_ORDER_MARGIN):
    validate_model_name(name)
    if not 0 <= recovery_rate <= 1:
        raise ValueError("recovery_rate must be between 0 and 1.")
    path = ARTIFACT_DIR / f"{name}_validation.joblib"
    if not path.is_file():
        raise FileNotFoundError("Validation predictions are not available; train the models first.")
    validation = joblib.load(path)
    labels = np.asarray(validation["y"])
    probabilities = np.asarray(validation["probabilities"])
    rows = []
    for threshold in np.linspace(0.0, 1.0, 101):
        tp, fp, profit = _business_profit(
            labels, probabilities, float(threshold), recovery_rate, nudge_cost, order_margin
        )
        rows.append({
            "threshold": round(float(threshold), 2),
            "true_positives": tp,
            "false_positives": fp,
            "estimated_profit": round(profit, 2),
            "validation_sessions": int(len(labels)),
        })
    return rows


def optimize_nudge(name, recovery_rate, nudge_cost, order_margin, threshold=None):
    rows = threshold_sweep(name, recovery_rate, nudge_cost, order_margin)
    selected = (
        min(rows, key=lambda row: abs(row["threshold"] - threshold))
        if threshold is not None
        else max(rows, key=lambda row: (row["estimated_profit"], row["threshold"]))
    )
    return {
        **selected,
        "model": name,
        "recovery_rate": recovery_rate,
        "nudge_cost_inr": nudge_cost,
        "recovered_order_margin_inr": order_margin,
        "recommended_threshold": max(rows, key=lambda row: (row["estimated_profit"], row["threshold"]))["threshold"],
        "scenario_estimate": True,
        "evaluation_split": "chronological validation threshold-selection subset",
        "formula": (
            f"TP × (₹{order_margin:.0f} × {recovery_rate:.3f} − ₹{nudge_cost:.0f}) "
            f"− FP × ₹{nudge_cost:.0f}"
        ),
        "actual_recovered_purchases": None,
        "realized_profit": None,
        "warning": "Abandonment risk does not show that an individual responds to a nudge. Recovery rate is an assumption.",
        "rows": rows,
    }


def global_importance(name):
    bundle, _ = load_model(name)
    estimator = bundle["estimator"]
    if name == "catboost":
        importance = estimator.get_feature_importance()
        names = FEATURES
    elif name == "adaboost":
        names = bundle["preprocessor"].get_feature_names_out().tolist()
        coefficients = np.stack([
            np.mean(np.abs(base_estimator.coef_), axis=0)
            for base_estimator in estimator.estimators_
        ])
        weights = estimator.estimator_weights_[:len(estimator.estimators_)]
        importance = np.average(coefficients, axis=0, weights=weights)
    else:
        names = bundle["preprocessor"].get_feature_names_out().tolist()
        importance = estimator.feature_importances_
    summarized = {}
    for name, value in zip(names, importance):
        feature = name.replace("numeric__", "").replace("categorical__", "")
        summarized[feature] = summarized.get(feature, 0.0) + float(value)
    total = sum(summarized.values()) or 1.0
    return sorted(
        [{"feature": feature, "importance": value / total} for feature, value in summarized.items()],
        key=lambda item: item["importance"],
        reverse=True,
    )


def monitoring_status(prediction_features=None):
    models = available_models()
    if not models["trained"]:
        return {
            "dataset_available": DATA_PATH.is_file(),
            "trained": False,
            "current_model": None,
            "drift": {"available": False, "reason": "Train a model before calculating feature PSI.", "features": []},
            "message": "Model monitoring becomes available after training on the supplied synthetic dataset.",
            "metrics_are_measured": True,
            "dataset_is_synthetic": True,
        }
    manifest = json.loads((ARTIFACT_DIR / "manifest.json").read_text(encoding="utf-8"))
    df = get_dataset()
    feature_rows = prediction_features or []
    baseline_path = ARTIFACT_DIR / "drift_baseline.joblib"
    drift = (
        _calculate_drift(joblib.load(baseline_path), feature_rows)
        if baseline_path.is_file()
        else {"available": False, "reason": "Training baseline is unavailable.", "features": []}
    )
    return {
        "dataset_available": True,
        "trained": True,
        "dataset_is_synthetic": True,
        "current_model": models["selected_model"],
        "trained_at": models["trained_at"],
        "metrics": next(result["metrics"] for result in models["models"] if result["name"] == models["selected_model"]),
        "split": manifest["split"],
        "data_quality": {
            "missing_cells": int(df.isna().sum().sum()),
            "duplicate_rows": int(df.duplicated().sum()),
            "invalid_timestamps": int(df["session_timestamp"].isna().sum()),
        },
        "drift": drift,
        "metrics_are_measured": True,
        "dataset_is_synthetic": True,
        "drift_note": "PSI uses saved simulator inputs as a small exploratory sample, not as a representative production stream.",
    }
