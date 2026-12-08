import json
import threading
import time
import uuid
import warnings
from pathlib import Path
from typing import Any, Callable

import joblib
import numpy as np
import optuna
import pandas as pd
from sklearn.cluster import DBSCAN, AgglomerativeClustering, KMeans
from sklearn.compose import ColumnTransformer
from sklearn.decomposition import PCA
from sklearn.ensemble import (
    AdaBoostClassifier,
    GradientBoostingClassifier,
    IsolationForest,
    RandomForestClassifier,
    RandomForestRegressor,
)
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    calinski_harabasz_score,
    confusion_matrix,
    davies_bouldin_score,
    f1_score,
    mean_absolute_error,
    mean_squared_error,
    precision_score,
    recall_score,
    r2_score,
    roc_auc_score,
    silhouette_score,
)
from sklearn.model_selection import train_test_split
from sklearn.neighbors import LocalOutlierFactor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import LabelEncoder, OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor
from sqlalchemy.orm import Session
from xgboost import XGBClassifier, XGBRegressor

from app.models.records import UniversalTrainingRun, UploadedDataset
from app.services.universal.explainer import compute_global_explainability
from app.services.universal.recommender import recommend_algorithms
from app.services.universal.storage import load_dataset_frame

optuna.logging.set_verbosity(optuna.logging.WARNING)
SEED = 42


class TrainingCancelledError(Exception):
    """Raised when an active training run is cancelled safely."""


def _check_cancel(cancel_event: threading.Event | None):
    if cancel_event is not None and cancel_event.is_set():
        raise TrainingCancelledError("Training run was cancelled by user.")


def _fit_diagnosis(train_score: float, val_score: float) -> tuple[float, str]:
    gap = round(float(train_score - val_score), 4)
    if val_score < 0.45 and train_score < 0.50:
        return gap, "underfitting_risk"
    if gap > 0.12:
        return gap, "overfitting_risk"
    return gap, "well_fitted"


def _expand_datetime_features(frame: pd.DataFrame, datetime_feature_cols: list[str]) -> pd.DataFrame:
    out = frame.copy()
    for col in datetime_feature_cols:
        parsed = pd.to_datetime(out[col], errors="coerce", format="mixed")
        out[f"{col}__year"] = parsed.dt.year
        out[f"{col}__month"] = parsed.dt.month
        out[f"{col}__dayofweek"] = parsed.dt.dayofweek
        out[f"{col}__hour"] = parsed.dt.hour
        out = out.drop(columns=[col])
    return out


def _normalize_tabular_frame(
    frame: pd.DataFrame,
    numeric_cols: list[str],
    categorical_cols: list[str],
    datetime_feature_cols: list[str],
) -> pd.DataFrame:
    out = _expand_datetime_features(frame, datetime_feature_cols)
    for col in numeric_cols:
        if col in out.columns:
            out[col] = pd.to_numeric(out[col], errors="coerce")
    for col in categorical_cols:
        if col in out.columns:
            out[col] = out[col].map(lambda v: "__missing__" if pd.isna(v) else str(v).strip())
    return out


def _build_preprocessor(numeric_cols: list[str], categorical_cols: list[str]) -> ColumnTransformer:
    transformers = []
    if numeric_cols:
        transformers.append((
            "numeric",
            Pipeline([
                ("imputer", SimpleImputer(strategy="median")),
                ("scaler", StandardScaler()),
            ]),
            numeric_cols,
        ))
    if categorical_cols:
        transformers.append((
            "categorical",
            Pipeline([
                ("imputer", SimpleImputer(strategy="constant", fill_value="__missing__")),
                ("onehot", OneHotEncoder(handle_unknown="ignore", max_categories=30, sparse_output=False)),
            ]),
            categorical_cols,
        ))
    return ColumnTransformer(transformers, remainder="drop")


def _extract_feature_importance(estimator: Any, preprocessor: ColumnTransformer) -> list[dict[str, Any]]:
    try:
        names = preprocessor.get_feature_names_out().tolist()
    except Exception:
        return []

    raw_scores = None
    if hasattr(estimator, "feature_importances_"):
        raw_scores = np.asarray(estimator.feature_importances_, dtype=float)
    elif hasattr(estimator, "coef_"):
        coef = np.asarray(estimator.coef_, dtype=float)
        raw_scores = np.mean(np.abs(coef), axis=0) if coef.ndim > 1 else np.abs(coef)

    if raw_scores is None or len(raw_scores) != len(names):
        return []

    grouped: dict[str, float] = {}
    for name, score in zip(names, raw_scores):
        clean = str(name).replace("numeric__", "").replace("categorical__", "")
        # Collapse one-hot suffixes back to base column name when possible
        base = clean.split("_")[0] if clean not in names else clean
        # Match against original feature names safely by checking prefix
        matched = clean
        for prefix_part in grouped:
            if clean.startswith(prefix_part + "_"):
                matched = prefix_part
                break
        grouped[matched] = grouped.get(matched, 0.0) + float(score)

    total = sum(grouped.values()) or 1.0
    ranked = sorted(
        [{"feature": k, "importance": round(v / total, 5)} for k, v in grouped.items()],
        key=lambda item: item["importance"],
        reverse=True,
    )
    return ranked[:20]


def _extract_feature_importance_by_schema(
    estimator: Any,
    preprocessor: ColumnTransformer,
    raw_feature_names: list[str],
) -> list[dict[str, Any]]:
    try:
        names = preprocessor.get_feature_names_out().tolist()
    except Exception:
        return []

    raw_scores = None
    if hasattr(estimator, "feature_importances_"):
        raw_scores = np.asarray(estimator.feature_importances_, dtype=float)
    elif hasattr(estimator, "coef_"):
        coef = np.asarray(estimator.coef_, dtype=float)
        raw_scores = np.mean(np.abs(coef), axis=0) if coef.ndim > 1 else np.abs(coef)

    if raw_scores is None or len(raw_scores) != len(names):
        return []

    sorted_raw = sorted(raw_feature_names, key=len, reverse=True)
    grouped: dict[str, float] = {}
    for enc_name, score in zip(names, raw_scores):
        clean = str(enc_name).replace("numeric__", "").replace("categorical__", "")
        base = clean.split("__")[0] if "__" in clean else clean
        for candidate in sorted_raw:
            if clean == candidate or clean.startswith(f"{candidate}_"):
                base = candidate
                break
        grouped[base] = grouped.get(base, 0.0) + float(score)

    total = sum(grouped.values()) or 1.0
    return sorted(
        [{"feature": k, "importance": round(v / total, 5)} for k, v in grouped.items()],
        key=lambda item: item["importance"],
        reverse=True,
    )[:20]


def _prepare_tabular_features(
    df: pd.DataFrame,
    profile: dict[str, Any],
    excluded: set[str],
) -> tuple[list[str], list[str], list[str], list[str], list[dict[str, Any]]]:
    raw_features: list[str] = []
    numeric_cols: list[str] = []
    categorical_cols: list[str] = []
    datetime_feature_cols: list[str] = []
    feature_schema: list[dict[str, Any]] = []

    for col_info in profile["columns"]:
        col = col_info["name"]
        role = col_info["inferred_role"]
        if col in excluded:
            continue
        if role in {"identifier_candidate", "text"}:
            continue
        if col_info["unique_count"] <= 1 or col_info["missing_pct"] >= 95.0:
            continue

        raw_features.append(col)
        if role == "numeric":
            numeric_cols.append(col)
            stats = col_info.get("stats") or {}
            feature_schema.append({
                "name": col,
                "kind": "numeric",
                "default": stats.get("median", 0.0),
                "min": stats.get("min"),
                "max": stats.get("max"),
                "options": None,
            })
        elif role == "datetime":
            datetime_feature_cols.append(col)
            numeric_cols.extend([f"{col}__year", f"{col}__month", f"{col}__dayofweek", f"{col}__hour"])
            stats = col_info.get("stats") or {}
            feature_schema.append({
                "name": col,
                "kind": "datetime",
                "default": stats.get("max") or "2025-01-01T00:00:00",
                "min": stats.get("min"),
                "max": stats.get("max"),
                "options": None,
            })
        else:
            categorical_cols.append(col)
            top_vals = [str(item["value"]) for item in (col_info.get("top_values") or [])]
            unique_vals = [str(v) for v in df[col].dropna().astype(str).unique()[:40].tolist()]
            options = list(dict.fromkeys(top_vals + unique_vals))
            feature_schema.append({
                "name": col,
                "kind": "boolean" if role == "boolean" else "categorical",
                "default": options[0] if options else "__missing__",
                "min": None,
                "max": None,
                "options": options,
            })

    if not raw_features:
        raise ValueError("No usable predictive features remain after excluding target and identifier columns.")

    return raw_features, numeric_cols, categorical_cols, datetime_feature_cols, feature_schema


def _build_classifier(algo: str, params: dict[str, Any], n_classes: int):
    if algo == "logistic_regression":
        return LogisticRegression(C=params["C"], max_iter=1000, class_weight="balanced", random_state=SEED)
    if algo == "decision_tree":
        return DecisionTreeClassifier(
            max_depth=params["max_depth"],
            min_samples_split=params["min_samples_split"],
            class_weight="balanced",
            random_state=SEED,
        )
    if algo == "random_forest":
        return RandomForestClassifier(
            n_estimators=params["n_estimators"],
            max_depth=params["max_depth"],
            class_weight="balanced",
            n_jobs=4,
            random_state=SEED,
        )
    if algo == "adaboost":
        return AdaBoostClassifier(
            n_estimators=params["n_estimators"],
            learning_rate=params["learning_rate"],
            random_state=SEED,
        )
    if algo == "gradient_boosting":
        return GradientBoostingClassifier(
            n_estimators=params["n_estimators"],
            learning_rate=params["learning_rate"],
            max_depth=params["max_depth"],
            random_state=SEED,
        )
    if algo == "xgboost":
        return XGBClassifier(
            n_estimators=params["n_estimators"],
            max_depth=params["max_depth"],
            learning_rate=params["learning_rate"],
            subsample=params["subsample"],
            eval_metric="mlogloss" if n_classes > 2 else "logloss",
            tree_method="hist",
            n_jobs=4,
            random_state=SEED,
        )
    if algo == "catboost":
        from catboost import CatBoostClassifier

        return CatBoostClassifier(
            iterations=params["iterations"],
            depth=params["depth"],
            learning_rate=params["learning_rate"],
            auto_class_weights="Balanced",
            random_seed=SEED,
            thread_count=4,
            verbose=False,
            allow_writing_files=False,
        )
    raise ValueError(f"Unsupported classification algorithm '{algo}'.")


def _suggest_clf_params(trial: optuna.Trial, algo: str) -> dict[str, Any]:
    if algo == "logistic_regression":
        return {"C": trial.suggest_float("C", 0.05, 10.0, log=True)}
    if algo == "decision_tree":
        return {
            "max_depth": trial.suggest_int("max_depth", 3, 14),
            "min_samples_split": trial.suggest_int("min_samples_split", 2, 16),
        }
    if algo == "random_forest":
        return {
            "n_estimators": trial.suggest_int("n_estimators", 60, 180, step=40),
            "max_depth": trial.suggest_int("max_depth", 4, 16),
        }
    if algo == "adaboost":
        return {
            "n_estimators": trial.suggest_int("n_estimators", 50, 180, step=30),
            "learning_rate": trial.suggest_float("learning_rate", 0.05, 1.0, log=True),
        }
    if algo == "gradient_boosting":
        return {
            "n_estimators": trial.suggest_int("n_estimators", 60, 180, step=40),
            "learning_rate": trial.suggest_float("learning_rate", 0.03, 0.2, log=True),
            "max_depth": trial.suggest_int("max_depth", 2, 5),
        }
    if algo == "xgboost":
        return {
            "n_estimators": trial.suggest_int("n_estimators", 80, 200, step=40),
            "max_depth": trial.suggest_int("max_depth", 3, 7),
            "learning_rate": trial.suggest_float("learning_rate", 0.03, 0.2, log=True),
            "subsample": trial.suggest_float("subsample", 0.75, 1.0),
        }
    return {
        "iterations": trial.suggest_int("iterations", 100, 260, step=40),
        "depth": trial.suggest_int("depth", 4, 7),
        "learning_rate": trial.suggest_float("learning_rate", 0.03, 0.2, log=True),
    }


def _train_classification(
    df: pd.DataFrame,
    profile: dict[str, Any],
    artifact_dir: Path,
    target_column: str,
    datetime_column: str | None,
    excluded: set[str],
    selected_algos: list[dict[str, Any]],
    tuning_trials: int,
    progress_callback: Callable[[str, int, dict[str, str]], None] | None = None,
    cancel_event: threading.Event | None = None,
) -> dict[str, Any]:
    if target_column not in df.columns:
        raise ValueError(f"Target column '{target_column}' not found in dataset.")
    work = df.loc[df[target_column].notna()].copy()
    if len(work) < 15:
        raise ValueError("At least 15 non-null target rows are required for classification.")

    raw_features, numeric_cols, categorical_cols, dt_feature_cols, feature_schema = _prepare_tabular_features(
        work, profile, excluded | {target_column}
    )

    if datetime_column and datetime_column in work.columns:
        work["_sort_dt"] = pd.to_datetime(work[datetime_column], errors="coerce", format="mixed")
        work = work.dropna(subset=["_sort_dt"]).sort_values("_sort_dt").drop(columns=["_sort_dt"])

    encoder = LabelEncoder()
    y_all = encoder.fit_transform(work[target_column].astype(str))
    classes = [str(c) for c in encoder.classes_]
    n_classes = len(classes)
    if n_classes < 2:
        raise ValueError("Classification requires at least 2 distinct target classes.")
    if n_classes > 20:
        raise ValueError(f"Target '{target_column}' has {n_classes} classes (> 20); use Regression instead.")

    counts = np.bincount(y_all)
    if counts.min() < 2:
        raise ValueError("Every target class must have at least 2 samples for train/validation/test evaluation.")

    x_all = _normalize_tabular_frame(work[raw_features], numeric_cols, categorical_cols, dt_feature_cols)

    if datetime_column and datetime_column in work.columns:
        n = len(x_all)
        i1, i2 = int(n * 0.70), int(n * 0.85)
        x_train, y_train = x_all.iloc[:i1], y_all[:i1]
        x_val, y_val = x_all.iloc[i1:i2], y_all[i1:i2]
        x_test, y_test = x_all.iloc[i2:], y_all[i2:]
        split_strategy = f"chronological 70/15/15 by {datetime_column}"
    else:
        strat_1 = y_all if counts.min() >= 3 else None
        x_temp, x_test, y_temp, y_test = train_test_split(x_all, y_all, test_size=0.15, random_state=SEED, stratify=strat_1)
        temp_counts = np.bincount(y_temp, minlength=n_classes)
        strat_2 = y_temp if temp_counts.min() >= 2 else None
        x_train, x_val, y_train, y_val = train_test_split(x_temp, y_temp, test_size=0.1765, random_state=SEED, stratify=strat_2)
        split_strategy = "stratified 70/15/15 split"

    preprocessor = _build_preprocessor(numeric_cols, categorical_cols)
    x_train_t = preprocessor.fit_transform(x_train)
    x_val_t = preprocessor.transform(x_val)
    x_test_t = preprocessor.transform(x_test)

    models_out: list[dict[str, Any]] = []
    model_statuses = {item["id"]: "pending" for item in selected_algos}
    best_bundle_for_shap = None
    best_val_for_shap = -1.0

    for idx, item in enumerate(selected_algos):
        _check_cancel(cancel_event)
        algo = item["id"]
        model_statuses[algo] = "training"
        if progress_callback:
            pct = 35 + int((idx / max(len(selected_algos), 1)) * 45)
            progress_callback("model_training", pct, dict(model_statuses))

        started = time.perf_counter()
        study = optuna.create_study(direction="maximize", sampler=optuna.samplers.TPESampler(seed=SEED))

        def objective(trial: optuna.Trial):
            _check_cancel(cancel_event)
            params = _suggest_clf_params(trial, algo)
            est = _build_classifier(algo, params, n_classes)
            est.fit(x_train_t, y_train)
            preds = est.predict(x_val_t)
            return float(f1_score(y_val, preds, average="macro", zero_division=0))

        study.optimize(objective, n_trials=max(1, tuning_trials), show_progress_bar=False)
        best_params = dict(study.best_params)
        estimator = _build_classifier(algo, best_params, n_classes)
        estimator.fit(x_train_t, y_train)

        train_f1 = float(f1_score(y_train, estimator.predict(x_train_t), average="macro", zero_division=0))
        val_f1 = float(f1_score(y_val, estimator.predict(x_val_t), average="macro", zero_division=0))
        gap, fit_diag = _fit_diagnosis(train_f1, val_f1)
        test_preds = estimator.predict(x_test_t)
        avg_mode = "binary" if n_classes == 2 else "macro"

        roc_auc = None
        pr_auc = None
        if hasattr(estimator, "predict_proba"):
            probs = estimator.predict_proba(x_test_t)
            try:
                if n_classes == 2 and len(np.unique(y_test)) == 2:
                    roc_auc = float(roc_auc_score(y_test, probs[:, 1]))
                    pr_auc = float(average_precision_score(y_test, probs[:, 1]))
                elif n_classes > 2 and len(np.unique(y_test)) == n_classes:
                    roc_auc = float(roc_auc_score(y_test, probs, multi_class="ovr", average="macro"))
            except ValueError:
                pass

        cm = confusion_matrix(y_test, test_preds, labels=list(range(n_classes)))
        elapsed = round(time.perf_counter() - started, 3)

        bundle = {
            "task_type": "classification",
            "algorithm": algo,
            "preprocessor": preprocessor,
            "estimator": estimator,
            "classes": classes,
            "raw_features": raw_features,
            "numeric_cols": numeric_cols,
            "categorical_cols": categorical_cols,
            "datetime_feature_cols": dt_feature_cols,
        }
        joblib.dump(bundle, artifact_dir / f"{algo}.joblib")
        model_statuses[algo] = "completed"
        if val_f1 >= best_val_for_shap:
            best_val_for_shap = val_f1
            best_bundle_for_shap = bundle

        models_out.append({
            "name": algo,
            "label": item["label"],
            "selection_score": round(val_f1, 4),
            "best_params": best_params,
            "feature_importance": _extract_feature_importance_by_schema(estimator, preprocessor, raw_features),
            "metrics": {
                "accuracy": round(float(accuracy_score(y_test, test_preds)), 4),
                "precision": round(float(precision_score(y_test, test_preds, average=avg_mode, zero_division=0)), 4),
                "recall": round(float(recall_score(y_test, test_preds, average=avg_mode, zero_division=0)), 4),
                "f1_score": round(float(f1_score(y_test, test_preds, average=avg_mode, zero_division=0)), 4),
                "roc_auc": round(roc_auc, 4) if roc_auc is not None else None,
                "pr_auc": round(pr_auc, 4) if pr_auc is not None else None,
                "train_f1": round(train_f1, 4),
                "validation_f1": round(val_f1, 4),
                "generalization_gap": gap,
                "fit_diagnosis": fit_diag,
                "confusion_matrix": {"labels": classes, "matrix": cm.tolist()},
                "training_time_seconds": elapsed,
            },
        })

    if progress_callback:
        progress_callback("explainability_generation", 88, dict(model_statuses))
    best = max(models_out, key=lambda m: m["selection_score"])
    explainability = (
        compute_global_explainability(best_bundle_for_shap, x_test, raw_features, best["feature_importance"])
        if best_bundle_for_shap else {}
    )
    return {
        "selected_model": best["name"],
        "selection_basis": "Validation macro F1 score",
        "split_summary": {
            "strategy": split_strategy,
            "train_rows": int(len(x_train)),
            "validation_rows": int(len(x_val)),
            "test_rows": int(len(x_test)),
            "classes": classes,
        },
        "models": models_out,
        "feature_schema": feature_schema,
        "explainability": explainability,
        "model_statuses": model_statuses,
    }


def _build_regressor(algo: str, params: dict[str, Any]):
    if algo == "linear_regression":
        return Ridge(alpha=params["alpha"], random_state=SEED)
    if algo == "decision_tree_regressor":
        return DecisionTreeRegressor(
            max_depth=params["max_depth"],
            min_samples_split=params["min_samples_split"],
            random_state=SEED,
        )
    if algo == "random_forest_regressor":
        return RandomForestRegressor(
            n_estimators=params["n_estimators"],
            max_depth=params["max_depth"],
            n_jobs=4,
            random_state=SEED,
        )
    if algo == "xgboost_regressor":
        return XGBRegressor(
            n_estimators=params["n_estimators"],
            max_depth=params["max_depth"],
            learning_rate=params["learning_rate"],
            subsample=params["subsample"],
            tree_method="hist",
            n_jobs=4,
            random_state=SEED,
        )
    if algo == "catboost_regressor":
        from catboost import CatBoostRegressor

        return CatBoostRegressor(
            iterations=params["iterations"],
            depth=params["depth"],
            learning_rate=params["learning_rate"],
            random_seed=SEED,
            thread_count=4,
            verbose=False,
            allow_writing_files=False,
        )
    raise ValueError(f"Unsupported regression algorithm '{algo}'.")


def _suggest_reg_params(trial: optuna.Trial, algo: str) -> dict[str, Any]:
    if algo == "linear_regression":
        return {"alpha": trial.suggest_float("alpha", 0.01, 25.0, log=True)}
    if algo == "decision_tree_regressor":
        return {
            "max_depth": trial.suggest_int("max_depth", 3, 14),
            "min_samples_split": trial.suggest_int("min_samples_split", 2, 16),
        }
    if algo == "random_forest_regressor":
        return {
            "n_estimators": trial.suggest_int("n_estimators", 60, 180, step=40),
            "max_depth": trial.suggest_int("max_depth", 4, 16),
        }
    if algo == "xgboost_regressor":
        return {
            "n_estimators": trial.suggest_int("n_estimators", 80, 200, step=40),
            "max_depth": trial.suggest_int("max_depth", 3, 7),
            "learning_rate": trial.suggest_float("learning_rate", 0.03, 0.2, log=True),
            "subsample": trial.suggest_float("subsample", 0.75, 1.0),
        }
    return {
        "iterations": trial.suggest_int("iterations", 100, 260, step=40),
        "depth": trial.suggest_int("depth", 4, 7),
        "learning_rate": trial.suggest_float("learning_rate", 0.03, 0.2, log=True),
    }


def _train_regression(
    df: pd.DataFrame,
    profile: dict[str, Any],
    artifact_dir: Path,
    target_column: str,
    datetime_column: str | None,
    excluded: set[str],
    selected_algos: list[dict[str, Any]],
    tuning_trials: int,
    progress_callback: Callable[[str, int, dict[str, str]], None] | None = None,
    cancel_event: threading.Event | None = None,
) -> dict[str, Any]:
    if target_column not in df.columns:
        raise ValueError(f"Target column '{target_column}' not found in dataset.")
    work = df.copy()
    work[target_column] = pd.to_numeric(work[target_column], errors="coerce")
    work = work.dropna(subset=[target_column])
    if len(work) < 15:
        raise ValueError("At least 15 valid numeric target rows are required for regression.")

    raw_features, numeric_cols, categorical_cols, dt_feature_cols, feature_schema = _prepare_tabular_features(
        work, profile, excluded | {target_column}
    )

    if datetime_column and datetime_column in work.columns:
        work["_sort_dt"] = pd.to_datetime(work[datetime_column], errors="coerce", format="mixed")
        work = work.dropna(subset=["_sort_dt"]).sort_values("_sort_dt").drop(columns=["_sort_dt"])

    y_all = work[target_column].to_numpy(dtype=float)
    x_all = _normalize_tabular_frame(work[raw_features], numeric_cols, categorical_cols, dt_feature_cols)

    if datetime_column and datetime_column in work.columns:
        n = len(x_all)
        i1, i2 = int(n * 0.70), int(n * 0.85)
        x_train, y_train = x_all.iloc[:i1], y_all[:i1]
        x_val, y_val = x_all.iloc[i1:i2], y_all[i1:i2]
        x_test, y_test = x_all.iloc[i2:], y_all[i2:]
        split_strategy = f"chronological 70/15/15 by {datetime_column}"
    else:
        x_temp, x_test, y_temp, y_test = train_test_split(x_all, y_all, test_size=0.15, random_state=SEED)
        x_train, x_val, y_train, y_val = train_test_split(x_temp, y_temp, test_size=0.1765, random_state=SEED)
        split_strategy = "70/15/15 train/validation/test split"

    preprocessor = _build_preprocessor(numeric_cols, categorical_cols)
    x_train_t = preprocessor.fit_transform(x_train)
    x_val_t = preprocessor.transform(x_val)
    x_test_t = preprocessor.transform(x_test)

    models_out: list[dict[str, Any]] = []
    model_statuses = {item["id"]: "pending" for item in selected_algos}
    best_bundle_for_shap = None
    best_val_score_for_shap = -float("inf")

    for idx, item in enumerate(selected_algos):
        _check_cancel(cancel_event)
        algo = item["id"]
        model_statuses[algo] = "training"
        if progress_callback:
            pct = 35 + int((idx / max(len(selected_algos), 1)) * 45)
            progress_callback("model_training", pct, dict(model_statuses))

        started = time.perf_counter()
        study = optuna.create_study(direction="minimize", sampler=optuna.samplers.TPESampler(seed=SEED))

        def objective(trial: optuna.Trial):
            _check_cancel(cancel_event)
            params = _suggest_reg_params(trial, algo)
            est = _build_regressor(algo, params)
            est.fit(x_train_t, y_train)
            preds = est.predict(x_val_t)
            return float(np.sqrt(mean_squared_error(y_val, preds)))

        study.optimize(objective, n_trials=max(1, tuning_trials), show_progress_bar=False)
        best_params = dict(study.best_params)
        estimator = _build_regressor(algo, best_params)
        estimator.fit(x_train_t, y_train)

        train_r2 = float(r2_score(y_train, estimator.predict(x_train_t)))
        val_preds = estimator.predict(x_val_t)
        val_r2 = float(r2_score(y_val, val_preds))
        val_rmse = float(np.sqrt(mean_squared_error(y_val, val_preds)))
        gap, fit_diag = _fit_diagnosis(train_r2, val_r2)

        test_preds = estimator.predict(x_test_t)
        residuals = y_test - test_preds
        mse = float(mean_squared_error(y_test, test_preds))
        rmse = float(np.sqrt(mse))
        mae = float(mean_absolute_error(y_test, test_preds))
        r2 = float(r2_score(y_test, test_preds))
        residual_std = float(np.std(residuals)) if len(y_test) > 1 else rmse
        elapsed = round(time.perf_counter() - started, 3)

        # Residual diagnostics
        res_counts, res_edges = np.histogram(residuals, bins=min(10, max(4, len(residuals))))
        residual_analysis = {
            "mean_residual": round(float(np.mean(residuals)), 4),
            "std_residual": round(residual_std, 4),
            "histogram": [
                {"range": f"{res_edges[i]:.1f}–{res_edges[i+1]:.1f}", "count": int(c)}
                for i, c in enumerate(res_counts)
            ],
            "sample_points": [
                {"actual": round(float(a), 3), "predicted": round(float(p), 3), "residual": round(float(a - p), 3)}
                for a, p in list(zip(y_test, test_preds))[:80]
            ],
        }

        bundle = {
            "task_type": "regression",
            "algorithm": algo,
            "preprocessor": preprocessor,
            "estimator": estimator,
            "residual_std": residual_std,
            "target_min": float(np.min(y_all)),
            "target_max": float(np.max(y_all)),
            "raw_features": raw_features,
            "numeric_cols": numeric_cols,
            "categorical_cols": categorical_cols,
            "datetime_feature_cols": dt_feature_cols,
        }
        joblib.dump(bundle, artifact_dir / f"{algo}.joblib")
        model_statuses[algo] = "completed"
        if -val_rmse >= best_val_score_for_shap:
            best_val_score_for_shap = -val_rmse
            best_bundle_for_shap = bundle

        models_out.append({
            "name": algo,
            "label": item["label"],
            "selection_score": round(-val_rmse, 4),
            "best_params": best_params,
            "feature_importance": _extract_feature_importance_by_schema(estimator, preprocessor, raw_features),
            "metrics": {
                "mae": round(mae, 4),
                "mse": round(mse, 4),
                "rmse": round(rmse, 4),
                "r2": round(r2, 4),
                "train_r2": round(train_r2, 4),
                "validation_r2": round(val_r2, 4),
                "generalization_gap": gap,
                "fit_diagnosis": fit_diag,
                "residual_std": round(residual_std, 4),
                "residual_analysis": residual_analysis,
                "training_time_seconds": elapsed,
            },
        })

    if progress_callback:
        progress_callback("explainability_generation", 88, dict(model_statuses))
    best = max(models_out, key=lambda m: m["selection_score"])
    explainability = (
        compute_global_explainability(best_bundle_for_shap, x_test, raw_features, best["feature_importance"])
        if best_bundle_for_shap else {}
    )
    return {
        "selected_model": best["name"],
        "selection_basis": "Lowest validation RMSE",
        "split_summary": {
            "strategy": split_strategy,
            "train_rows": int(len(x_train)),
            "validation_rows": int(len(x_val)),
            "test_rows": int(len(x_test)),
        },
        "models": models_out,
        "feature_schema": feature_schema,
        "explainability": explainability,
        "model_statuses": model_statuses,
    }


def _train_clustering(
    df: pd.DataFrame,
    profile: dict[str, Any],
    artifact_dir: Path,
    excluded: set[str],
    selected_algos: list[dict[str, Any]],
    progress_callback: Callable[[str, int, dict[str, str]], None] | None = None,
    cancel_event: threading.Event | None = None,
) -> dict[str, Any]:
    raw_features, numeric_cols, categorical_cols, dt_feature_cols, feature_schema = _prepare_tabular_features(
        df, profile, excluded
    )
    x_norm = _normalize_tabular_frame(df[raw_features], numeric_cols, categorical_cols, dt_feature_cols)
    preprocessor = _build_preprocessor(numeric_cols, categorical_cols)
    x_t = preprocessor.fit_transform(x_norm)
    n_samples = len(x_t)
    if n_samples < 10:
        raise ValueError("Clustering requires at least 10 rows.")

    # Compute 2D PCA once for visual cluster plots
    pca_coords = None
    if x_t.shape[1] >= 2:
        pca = PCA(n_components=2, random_state=SEED)
        coords = pca.fit_transform(x_t)
        pca_coords = coords
    else:
        pca_coords = np.column_stack([x_t[:, 0], np.zeros(n_samples)])

    models_out: list[dict[str, Any]] = []
    model_statuses = {item["id"]: "pending" for item in selected_algos}
    for idx, item in enumerate(selected_algos):
        _check_cancel(cancel_event)
        algo = item["id"]
        model_statuses[algo] = "training"
        if progress_callback:
            pct = 35 + int((idx / max(len(selected_algos), 1)) * 45)
            progress_callback("model_training", pct, dict(model_statuses))
        started = time.perf_counter()
        best_labels = None
        best_sil = -1.0
        best_est = None
        best_params: dict[str, Any] = {}

        if algo == "kmeans":
            max_k = min(6, n_samples - 1)
            for k in range(2, max_k + 1):
                est = KMeans(n_clusters=k, n_init=10, random_state=SEED)
                labels = est.fit_predict(x_t)
                if len(set(labels)) < 2:
                    continue
                sil = float(silhouette_score(x_t, labels, sample_size=min(2000, n_samples), random_state=SEED))
                if sil > best_sil:
                    best_sil, best_labels, best_est, best_params = sil, labels, est, {"n_clusters": k}

        elif algo == "agglomerative":
            max_k = min(6, n_samples - 1)
            for k in range(2, max_k + 1):
                est = AgglomerativeClustering(n_clusters=k)
                labels = est.fit_predict(x_t)
                if len(set(labels)) < 2:
                    continue
                sil = float(silhouette_score(x_t, labels))
                if sil > best_sil:
                    best_sil, best_labels, best_est, best_params = sil, labels, est, {"n_clusters": k}

        elif algo == "dbscan":
            fit_x = x_t[:10000] if n_samples > 10000 else x_t
            for eps in (0.5, 0.8, 1.2, 1.8, 2.5):
                est = DBSCAN(eps=eps, min_samples=max(3, min(10, len(fit_x) // 20)))
                labels = est.fit_predict(fit_x)
                non_noise = labels != -1
                unique_clusters = set(labels[non_noise])
                if len(unique_clusters) >= 2 and non_noise.sum() >= 4:
                    sil = float(silhouette_score(fit_x[non_noise], labels[non_noise], sample_size=min(2000, int(non_noise.sum())), random_state=SEED))
                    if sil > best_sil:
                        best_sil, best_labels, best_est, best_params = sil, labels, est, {"eps": eps}
            if best_labels is None:
                # Fallback single-pass DBSCAN reporting diagnostic even if < 2 clusters found
                est = DBSCAN(eps=1.2, min_samples=4)
                best_labels = est.fit_predict(fit_x)
                best_est = est
                best_params = {"eps": 1.2}
                best_sil = -0.1

        if best_labels is None or best_est is None:
            continue

        # Compute centroids in transformed space so any clustering model supports inference
        unique_valid = sorted(c for c in set(best_labels) if c != -1)
        fit_matrix = x_t[:len(best_labels)]
        centroids = {
            int(c): fit_matrix[best_labels == c].mean(axis=0)
            for c in unique_valid
        }
        noise_count = int(np.sum(best_labels == -1))
        valid_mask = best_labels != -1
        db_score = None
        ch_score = None
        if len(unique_valid) >= 2 and valid_mask.sum() > len(unique_valid):
            db_score = round(float(davies_bouldin_score(fit_matrix[valid_mask], best_labels[valid_mask])), 4)
            ch_score = round(float(calinski_harabasz_score(fit_matrix[valid_mask], best_labels[valid_mask])), 2)

        cluster_sizes = [
            {"cluster": int(c), "count": int(np.sum(best_labels == c))}
            for c in unique_valid
        ]
        # Sample up to 250 PCA points for scatter visualization
        step = max(1, len(best_labels) // 250)
        pca_points = [
            {"pc1": round(float(pca_coords[i, 0]), 3), "pc2": round(float(pca_coords[i, 1]), 3), "cluster": int(best_labels[i])}
            for i in range(0, len(best_labels), step)
        ]

        elapsed = round(time.perf_counter() - started, 3)
        bundle = {
            "task_type": "clustering",
            "algorithm": algo,
            "preprocessor": preprocessor,
            "estimator": best_est,
            "centroids": centroids,
            "raw_features": raw_features,
            "numeric_cols": numeric_cols,
            "categorical_cols": categorical_cols,
            "datetime_feature_cols": dt_feature_cols,
        }
        joblib.dump(bundle, artifact_dir / f"{algo}.joblib")
        model_statuses[algo] = "completed"

        models_out.append({
            "name": algo,
            "label": item["label"],
            "selection_score": round(best_sil, 4),
            "best_params": best_params,
            "feature_importance": [],
            "metrics": {
                "silhouette_score": round(best_sil, 4),
                "davies_bouldin": db_score,
                "calinski_harabasz": ch_score,
                "n_clusters": len(unique_valid),
                "noise_points": noise_count,
                "cluster_sizes": cluster_sizes,
                "pca_points": pca_points,
                "training_time_seconds": elapsed,
            },
        })

    if not models_out:
        raise ValueError("Clustering algorithms could not discover distinct clusters on this dataset.")

    best = max(models_out, key=lambda m: m["selection_score"])
    return {
        "selected_model": best["name"],
        "selection_basis": "Highest Silhouette score",
        "split_summary": {"strategy": "unsupervised full-feature fit", "rows_fitted": int(n_samples)},
        "models": models_out,
        "feature_schema": feature_schema,
    }


def _fit_lag_ridge(values: np.ndarray, n_lags: int) -> tuple[Ridge, int]:
    rows_x, rows_y = [], []
    for idx in range(n_lags, len(values)):
        rows_x.append(np.append(values[idx - n_lags:idx], float(idx)))
        rows_y.append(values[idx])
    model = Ridge(alpha=1.0, random_state=SEED)
    model.fit(np.asarray(rows_x), np.asarray(rows_y))
    return model, n_lags


def _predict_lag_ridge(model: Ridge, history: np.ndarray, n_lags: int, steps: int) -> np.ndarray:
    buf = list(history.astype(float))
    preds = []
    start_idx = len(buf)
    for step in range(steps):
        window = np.append(buf[-n_lags:], float(start_idx + step)).reshape(1, -1)
        nxt = float(model.predict(window)[0])
        preds.append(nxt)
        buf.append(nxt)
    return np.asarray(preds)


def _train_time_series(
    df: pd.DataFrame,
    artifact_dir: Path,
    target_column: str,
    datetime_column: str,
    selected_algos: list[dict[str, Any]],
    forecast_horizon: int = 12,
    progress_callback: Callable[[str, int, dict[str, str]], None] | None = None,
    cancel_event: threading.Event | None = None,
) -> dict[str, Any]:
    if not datetime_column or datetime_column not in df.columns:
        raise ValueError("Time-series forecasting requires a valid datetime column.")
    if not target_column or target_column not in df.columns:
        raise ValueError("Time-series forecasting requires a numeric target column.")

    ts = pd.DataFrame({
        "dt": pd.to_datetime(df[datetime_column], errors="coerce", format="mixed"),
        "val": pd.to_numeric(df[target_column], errors="coerce"),
    }).dropna()
    if len(ts) < 20:
        raise ValueError("At least 20 valid timestamp + target observations are required.")

    ts = ts.groupby("dt", as_index=False)["val"].mean().sort_values("dt").reset_index(drop=True)
    if len(ts) < 20:
        raise ValueError("At least 20 unique timestamps are required for forecasting.")

    values = ts["val"].to_numpy(dtype=float)
    dates = ts["dt"]
    split_idx = max(12, int(len(values) * 0.80))
    if split_idx >= len(values) - 2:
        split_idx = len(values) - 3
    train_vals, test_vals = values[:split_idx], values[split_idx:]

    diffs = dates.diff().dropna()
    median_delta = diffs.median() if not diffs.empty else pd.Timedelta(days=1)
    if pd.isna(median_delta) or median_delta <= pd.Timedelta(0):
        median_delta = pd.Timedelta(days=1)

    models_out: list[dict[str, Any]] = []
    model_statuses = {item["id"]: "pending" for item in selected_algos}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for idx, item in enumerate(selected_algos):
            _check_cancel(cancel_event)
            algo = item["id"]
            model_statuses[algo] = "training"
            if progress_callback:
                pct = 35 + int((idx / max(len(selected_algos), 1)) * 45)
                progress_callback("model_training", pct, dict(model_statuses))
            started = time.perf_counter()
            test_preds = None
            future_preds = None
            best_params: dict[str, Any] = {}

            if algo == "arima":
                from statsmodels.tsa.arima.model import ARIMA

                best_aic = float("inf")
                best_order = (1, 1, 1)
                for order in ((1, 1, 1), (2, 1, 1), (1, 1, 0), (0, 1, 1), (1, 0, 1)):
                    try:
                        fit_res = ARIMA(train_vals, order=order).fit()
                        if fit_res.aic < best_aic:
                            best_aic = fit_res.aic
                            best_order = order
                    except Exception:
                        continue
                holdout_fit = ARIMA(train_vals, order=best_order).fit()
                test_preds = np.asarray(holdout_fit.forecast(steps=len(test_vals)), dtype=float)
                full_fit = ARIMA(values, order=best_order).fit()
                future_preds = np.asarray(full_fit.forecast(steps=forecast_horizon), dtype=float)
                best_params = {"order": list(best_order)}

            elif algo == "exponential_smoothing":
                from statsmodels.tsa.holtwinters import ExponentialSmoothing

                try:
                    holdout_fit = ExponentialSmoothing(train_vals, trend="add", damped_trend=True).fit()
                    test_preds = np.asarray(holdout_fit.forecast(steps=len(test_vals)), dtype=float)
                    full_fit = ExponentialSmoothing(values, trend="add", damped_trend=True).fit()
                    future_preds = np.asarray(full_fit.forecast(steps=forecast_horizon), dtype=float)
                    best_params = {"trend": "add", "damped_trend": True}
                except Exception:
                    holdout_fit = ExponentialSmoothing(train_vals, trend=None).fit()
                    test_preds = np.asarray(holdout_fit.forecast(steps=len(test_vals)), dtype=float)
                    full_fit = ExponentialSmoothing(values, trend=None).fit()
                    future_preds = np.asarray(full_fit.forecast(steps=forecast_horizon), dtype=float)
                    best_params = {"trend": None}

            elif algo == "lag_ridge":
                n_lags = max(2, min(6, len(train_vals) // 3))
                ridge_holdout, _ = _fit_lag_ridge(train_vals, n_lags)
                test_preds = _predict_lag_ridge(ridge_holdout, train_vals, n_lags, len(test_vals))
                ridge_full, _ = _fit_lag_ridge(values, n_lags)
                future_preds = _predict_lag_ridge(ridge_full, values, n_lags, forecast_horizon)
                best_params = {"lags": n_lags}

            if test_preds is None or future_preds is None:
                continue

            mae = float(mean_absolute_error(test_vals, test_preds))
            rmse = float(np.sqrt(mean_squared_error(test_vals, test_preds)))
            denom = np.where(np.abs(test_vals) > 1e-6, np.abs(test_vals), 1.0)
            mape = float(np.mean(np.abs(test_vals - test_preds) / denom) * 100)
            residual_std = float(np.std(test_vals - test_preds)) if len(test_vals) > 1 else rmse

            # Build chart series: recent history + holdout comparison + future horizon
            history_start = max(0, split_idx - 25)
            series_rows = []
            for idx in range(history_start, len(values)):
                dt_str = dates.iloc[idx].strftime("%Y-%m-%d %H:%M") if dates.iloc[idx].hour or dates.iloc[idx].minute else dates.iloc[idx].strftime("%Y-%m-%d")
                row = {"date": dt_str, "actual": round(float(values[idx]), 4), "forecast": None}
                if idx >= split_idx:
                    row["forecast"] = round(float(test_preds[idx - split_idx]), 4)
                series_rows.append(row)

            last_dt = dates.iloc[-1]
            future_rows = []
            for step in range(1, forecast_horizon + 1):
                f_dt = last_dt + median_delta * step
                dt_str = f_dt.strftime("%Y-%m-%d %H:%M") if f_dt.hour or f_dt.minute else f_dt.strftime("%Y-%m-%d")
                val = float(future_preds[step - 1])
                margin = 1.96 * residual_std * np.sqrt(step / max(len(test_vals), 1))
                entry = {
                    "date": dt_str,
                    "actual": None,
                    "forecast": round(val, 4),
                    "lower": round(val - margin, 4),
                    "upper": round(val + margin, 4),
                }
                series_rows.append(entry)
                future_rows.append(entry)

            elapsed = round(time.perf_counter() - started, 3)
            bundle = {
                "task_type": "time_series",
                "algorithm": algo,
                "values": values.tolist(),
                "last_timestamp": last_dt.isoformat(),
                "step_seconds": float(median_delta.total_seconds()),
                "best_params": best_params,
                "residual_std": residual_std,
                "default_horizon": forecast_horizon,
                "future_preview": future_rows,
            }
            joblib.dump(bundle, artifact_dir / f"{algo}.joblib")
            model_statuses[algo] = "completed"

            models_out.append({
                "name": algo,
                "label": item["label"],
                "selection_score": round(-rmse, 4),
                "best_params": best_params,
                "feature_importance": [],
                "metrics": {
                    "mae": round(mae, 4),
                    "rmse": round(rmse, 4),
                    "mape": round(mape, 2),
                    "forecast_series": series_rows,
                    "future_forecast": future_rows,
                    "training_time_seconds": elapsed,
                },
            })

    if not models_out:
        raise ValueError("Time-series models failed to converge on this dataset.")

    best = max(models_out, key=lambda m: m["selection_score"])
    return {
        "selected_model": best["name"],
        "selection_basis": "Lowest chronological holdout RMSE",
        "split_summary": {
            "strategy": f"chronological 80/20 split by {datetime_column}",
            "train_points": int(split_idx),
            "test_points": int(len(test_vals)),
            "forecast_horizon": int(forecast_horizon),
        },
        "models": models_out,
        "feature_schema": [
            {
                "name": "horizon",
                "kind": "numeric",
                "default": forecast_horizon,
                "min": 1,
                "max": 60,
                "options": None,
            }
        ],
    }


def _train_anomaly_detection(
    df: pd.DataFrame,
    profile: dict[str, Any],
    artifact_dir: Path,
    excluded: set[str],
    selected_algos: list[dict[str, Any]],
    anomaly_label_column: str | None = None,
    progress_callback: Callable[[str, int, dict[str, str]], None] | None = None,
    cancel_event: threading.Event | None = None,
) -> dict[str, Any]:
    extra_excl = {anomaly_label_column} if anomaly_label_column else set()
    raw_features, numeric_cols, categorical_cols, dt_feature_cols, feature_schema = _prepare_tabular_features(
        df, profile, excluded | extra_excl
    )
    x_norm = _normalize_tabular_frame(df[raw_features], numeric_cols, categorical_cols, dt_feature_cols)

    has_labels = bool(anomaly_label_column and anomaly_label_column in df.columns and df[anomaly_label_column].nunique(dropna=True) == 2)
    y_eval = None
    if has_labels:
        # Map minority class to 1 (anomaly), majority to 0 (normal)
        vc = df[anomaly_label_column].value_counts()
        anomaly_val = vc.index[-1]
        y_all = (df[anomaly_label_column] == anomaly_val).astype(int).to_numpy()
        x_train, x_test, _, y_test = train_test_split(x_norm, y_all, test_size=0.30, random_state=SEED, stratify=y_all if vc.min() >= 2 else None)
        y_eval = y_test
        split_strategy = f"70/30 holdout evaluated against minority label '{anomaly_val}' in {anomaly_label_column}"
    else:
        x_train = x_norm
        x_test = x_norm
        split_strategy = "unsupervised outlier fit across dataset"

    preprocessor = _build_preprocessor(numeric_cols, categorical_cols)
    x_train_t = preprocessor.fit_transform(x_train)
    x_test_t = preprocessor.transform(x_test)

    models_out: list[dict[str, Any]] = []
    model_statuses = {item["id"]: "pending" for item in selected_algos}
    for idx, item in enumerate(selected_algos):
        _check_cancel(cancel_event)
        algo = item["id"]
        model_statuses[algo] = "training"
        if progress_callback:
            pct = 35 + int((idx / max(len(selected_algos), 1)) * 45)
            progress_callback("model_training", pct, dict(model_statuses))
        started = time.perf_counter()
        if algo == "isolation_forest":
            est = IsolationForest(n_estimators=150, contamination=0.05, random_state=SEED, n_jobs=4)
            est.fit(x_train_t)
            raw_pred = est.predict(x_test_t)  # -1 anomaly, 1 normal
            # Higher anomaly_score = more anomalous
            scores = -est.decision_function(x_test_t)
        elif algo == "local_outlier_factor":
            fit_x = x_train_t[:25000] if len(x_train_t) > 25000 else x_train_t
            est = LocalOutlierFactor(n_neighbors=min(20, max(5, len(fit_x) // 10)), contamination=0.05, novelty=True)
            est.fit(fit_x)
            raw_pred = est.predict(x_test_t)
            scores = -est.decision_function(x_test_t)
        else:
            continue

        is_anomaly = (raw_pred == -1).astype(int)
        anomaly_count = int(is_anomaly.sum())
        anomaly_rate = float(anomaly_count / max(len(is_anomaly), 1))

        counts, edges = np.histogram(scores, bins=10)
        score_hist = [
            {"range": f"{edges[i]:.2f}–{edges[i+1]:.2f}", "count": int(c)}
            for i, c in enumerate(counts)
        ]

        metrics: dict[str, Any] = {
            "anomaly_count": anomaly_count,
            "anomaly_rate": round(anomaly_rate, 4),
            "score_mean": round(float(np.mean(scores)), 4),
            "score_p95": round(float(np.quantile(scores, 0.95)), 4),
            "score_histogram": score_hist,
            "training_time_seconds": round(time.perf_counter() - started, 3),
        }
        sel_score = -abs(anomaly_rate - 0.05)  # Prefer realistic ~5% tail if unsupervised
        if y_eval is not None:
            prec = float(precision_score(y_eval, is_anomaly, zero_division=0))
            rec = float(recall_score(y_eval, is_anomaly, zero_division=0))
            f1 = float(f1_score(y_eval, is_anomaly, zero_division=0))
            roc = float(roc_auc_score(y_eval, scores)) if len(np.unique(y_eval)) == 2 else None
            metrics.update({
                "precision": round(prec, 4),
                "recall": round(rec, 4),
                "f1_score": round(f1, 4),
                "roc_auc": round(roc, 4) if roc is not None else None,
            })
            sel_score = f1

        bundle = {
            "task_type": "anomaly_detection",
            "algorithm": algo,
            "preprocessor": preprocessor,
            "estimator": est,
            "reference_scores": np.sort(scores).tolist(),
            "raw_features": raw_features,
            "numeric_cols": numeric_cols,
            "categorical_cols": categorical_cols,
            "datetime_feature_cols": dt_feature_cols,
        }
        joblib.dump(bundle, artifact_dir / f"{algo}.joblib")
        model_statuses[algo] = "completed"

        models_out.append({
            "name": algo,
            "label": item["label"],
            "selection_score": round(sel_score, 4),
            "best_params": {},
            "feature_importance": [],
            "metrics": metrics,
        })

    best = max(models_out, key=lambda m: m["selection_score"])
    return {
        "selected_model": best["name"],
        "selection_basis": "Validation F1 (when labeled) or tail separation",
        "split_summary": {"strategy": split_strategy, "evaluated_rows": int(len(x_test))},
        "models": models_out,
        "feature_schema": feature_schema,
    }


def train_universal_models(
    db: Session,
    record: UploadedDataset,
    task_type: str,
    target_column: str | None = None,
    datetime_column: str | None = None,
    excluded_columns: list[str] | None = None,
    algorithms: list[str] | None = None,
    tuning_trials: int = 3,
    forecast_horizon: int = 12,
    anomaly_label_column: str | None = None,
    run_id_override: str | None = None,
    progress_callback: Callable[[str, int, dict[str, str]], None] | None = None,
    cancel_event: threading.Event | None = None,
) -> UniversalTrainingRun:
    normalized_task = "classification" if task_type in {"binary_classification", "multiclass_classification"} else task_type
    _check_cancel(cancel_event)
    df = load_dataset_frame(record)
    profile = record.profile_json
    recommended = recommend_algorithms(normalized_task, df, profile, target_column)
    suitable = [item for item in recommended if item["suitable"]]
    if algorithms:
        wanted = set(algorithms)
        selected_algos = [item for item in suitable if item["id"] in wanted]
    else:
        selected_algos = [item for item in suitable if item["recommended"]] or suitable
    if not selected_algos:
        raise ValueError(f"No suitable algorithms are available for task '{normalized_task}' on this dataset.")

    run_id = run_id_override or f"run_{uuid.uuid4().hex[:10]}"
    run_artifact_dir = Path(record.artifact_dir) / run_id
    run_artifact_dir.mkdir(parents=True, exist_ok=True)
    excl_set = set(excluded_columns if excluded_columns is not None else (record.excluded_columns or []))

    if progress_callback:
        progress_callback("preprocessing", 25, {item["id"]: "pending" for item in selected_algos})

    if normalized_task == "classification":
        if not target_column:
            raise ValueError("Classification requires selecting a target column.")
        outcome = _train_classification(
            df, profile, run_artifact_dir, target_column, datetime_column,
            excl_set, selected_algos, tuning_trials, progress_callback, cancel_event,
        )
    elif normalized_task == "regression":
        if not target_column:
            raise ValueError("Regression requires selecting a target column.")
        outcome = _train_regression(
            df, profile, run_artifact_dir, target_column, datetime_column,
            excl_set, selected_algos, tuning_trials, progress_callback, cancel_event,
        )
    elif normalized_task == "clustering":
        outcome = _train_clustering(
            df, profile, run_artifact_dir, excl_set, selected_algos, progress_callback, cancel_event
        )
    elif normalized_task == "time_series":
        if not target_column or not datetime_column:
            raise ValueError("Time-series forecasting requires both a datetime column and a numeric target column.")
        outcome = _train_time_series(
            df, run_artifact_dir, target_column, datetime_column, selected_algos, forecast_horizon,
            progress_callback, cancel_event,
        )
    elif normalized_task == "anomaly_detection":
        outcome = _train_anomaly_detection(
            df, profile, run_artifact_dir, excl_set, selected_algos, anomaly_label_column,
            progress_callback, cancel_event,
        )
    else:
        raise ValueError(f"Unsupported task type '{task_type}'.")

    _check_cancel(cancel_event)
    manifest_path = run_artifact_dir / "manifest.json"
    manifest_payload = {
        "dataset_id": record.dataset_id,
        "dataset_sha256": record.sha256,
        "run_id": run_id,
        "task_type": normalized_task,
        "target_column": target_column,
        "datetime_column": datetime_column,
        "selected_model": outcome["selected_model"],
        "selection_basis": outcome["selection_basis"],
        "split_summary": outcome["split_summary"],
        "models": outcome["models"],
        "feature_schema": outcome["feature_schema"],
        "explainability": outcome.get("explainability", {}),
    }
    manifest_path.write_text(json.dumps(manifest_payload, indent=2), encoding="utf-8")

    # Persist user task/target selection and active run on successful completion only
    record.active_task = normalized_task
    record.target_column = target_column
    record.datetime_column = datetime_column
    record.active_run_id = run_id
    if excluded_columns is not None:
        record.excluded_columns = excluded_columns

    existing_run = db.query(UniversalTrainingRun).filter_by(run_id=run_id).one_or_none()
    if existing_run is None:
        run_record = UniversalTrainingRun(
            dataset_id=record.dataset_id,
            run_id=run_id,
            dataset_sha256=record.sha256,
            task_type=normalized_task,
            target_column=target_column,
            datetime_column=datetime_column,
            selected_model=outcome["selected_model"],
            status="completed",
            split_summary=outcome["split_summary"],
            results={
                "selection_basis": outcome["selection_basis"],
                "models": outcome["models"],
                "explainability": outcome.get("explainability", {}),
            },
            feature_schema=outcome["feature_schema"],
            manifest_path=str(manifest_path),
        )
        db.add(run_record)
    else:
        existing_run.dataset_sha256 = record.sha256
        existing_run.task_type = normalized_task
        existing_run.target_column = target_column
        existing_run.datetime_column = datetime_column
        existing_run.selected_model = outcome["selected_model"]
        existing_run.status = "completed"
        existing_run.split_summary = outcome["split_summary"]
        existing_run.results = {
            "selection_basis": outcome["selection_basis"],
            "models": outcome["models"],
            "explainability": outcome.get("explainability", {}),
        }
        existing_run.feature_schema = outcome["feature_schema"]
        existing_run.manifest_path = str(manifest_path)
        run_record = existing_run

    db.commit()
    db.refresh(run_record)
    return run_record
