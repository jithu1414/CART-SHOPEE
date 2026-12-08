import time
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sqlalchemy.orm import Session

from app.models.records import UniversalPrediction, UniversalTrainingRun, UploadedDataset
from app.services.universal.explainer import compute_local_explanation
from app.services.universal.trainer import _normalize_tabular_frame, _predict_lag_ridge


def predict_universal(
    db: Session,
    dataset: UploadedDataset,
    run: UniversalTrainingRun,
    input_features: dict[str, Any],
    model_name: str | None = None,
) -> dict[str, Any]:
    chosen_model = model_name or run.selected_model
    if not chosen_model:
        raise ValueError("No trained model is selected for this training run.")

    artifact_path = Path(run.manifest_path).parent / f"{chosen_model}.joblib"
    if not artifact_path.is_file():
        raise FileNotFoundError(f"Model artifact for '{chosen_model}' not found in isolated dataset directory.")

    bundle = joblib.load(artifact_path)
    task_type = bundle["task_type"]
    started = time.perf_counter()

    if task_type == "time_series":
        horizon = int(input_features.get("horizon", bundle.get("default_horizon", 12)))
        if not 1 <= horizon <= 60:
            raise ValueError("Forecast horizon must be between 1 and 60 periods.")
        algo = bundle["algorithm"]
        values = np.asarray(bundle["values"], dtype=float)
        residual_std = float(bundle.get("residual_std", 0.0))
        if algo == "arima":
            from statsmodels.tsa.arima.model import ARIMA

            fit = ARIMA(values, order=tuple(bundle["best_params"]["order"])).fit()
            preds = np.asarray(fit.forecast(steps=horizon), dtype=float)
        elif algo == "exponential_smoothing":
            from statsmodels.tsa.holtwinters import ExponentialSmoothing

            trend = bundle["best_params"].get("trend")
            damped = bool(bundle["best_params"].get("damped_trend", False))
            fit = ExponentialSmoothing(values, trend=trend, damped_trend=damped if trend else False).fit()
            preds = np.asarray(fit.forecast(steps=horizon), dtype=float)
        else:
            from app.services.universal.trainer import _fit_lag_ridge

            n_lags = int(bundle["best_params"]["lags"])
            ridge_m, _ = _fit_lag_ridge(values, n_lags)
            preds = _predict_lag_ridge(ridge_m, values, n_lags, horizon)

        last_dt = pd.to_datetime(bundle["last_timestamp"])
        step_sec = float(bundle.get("step_seconds", 86400.0))
        forecast_points = []
        for step in range(1, horizon + 1):
            f_dt = last_dt + pd.Timedelta(seconds=step_sec * step)
            val = float(preds[step - 1])
            margin = 1.96 * residual_std * np.sqrt(step)
            forecast_points.append({
                "step": step,
                "date": f_dt.strftime("%Y-%m-%d %H:%M") if f_dt.hour or f_dt.minute else f_dt.strftime("%Y-%m-%d"),
                "forecast": round(val, 4),
                "lower": round(val - margin, 4),
                "upper": round(val + margin, 4),
            })

        output = {
            "task_type": "time_series",
            "model": chosen_model,
            "horizon": horizon,
            "forecast": forecast_points,
            "summary": f"Generated {horizon}-step forecast using {chosen_model}.",
        }

    else:
        raw_features: list[str] = bundle["raw_features"]
        row_payload: dict[str, Any] = {}
        for field_spec in run.feature_schema:
            name = field_spec["name"]
            if name in input_features and input_features[name] is not None and input_features[name] != "":
                val = input_features[name]
            else:
                val = field_spec.get("default")
            if field_spec["kind"] == "numeric":
                try:
                    val = float(val)
                except (TypeError, ValueError) as exc:
                    raise ValueError(f"Feature '{name}' must be a valid number.") from exc
            row_payload[name] = val

        frame = pd.DataFrame([row_payload], columns=raw_features)
        norm = _normalize_tabular_frame(
            frame,
            bundle["numeric_cols"],
            bundle["categorical_cols"],
            bundle["datetime_feature_cols"],
        )
        x_t = bundle["preprocessor"].transform(norm)
        estimator = bundle["estimator"]

        if task_type == "classification":
            classes = bundle["classes"]
            pred_idx = int(estimator.predict(x_t)[0])
            predicted_label = classes[pred_idx]
            probabilities = {}
            confidence = None
            if hasattr(estimator, "predict_proba"):
                probs = estimator.predict_proba(x_t)[0]
                probabilities = {str(cls): round(float(p), 4) for cls, p in zip(classes, probs)}
                confidence = round(float(np.max(probs)), 4)
            local_expl = compute_local_explanation(bundle, norm, raw_features)
            output = {
                "task_type": "classification",
                "model": chosen_model,
                "predicted_class": predicted_label,
                "confidence": confidence,
                "probabilities": probabilities,
                "local_explanation": local_expl,
                "summary": f"Predicted '{predicted_label}'" + (f" ({confidence*100:.1f}% confidence)" if confidence is not None else ""),
            }

        elif task_type == "regression":
            pred_val = float(estimator.predict(x_t)[0])
            residual_std = float(bundle.get("residual_std", 0.0))
            margin = 1.96 * residual_std
            local_expl = compute_local_explanation(bundle, norm, raw_features)
            output = {
                "task_type": "regression",
                "model": chosen_model,
                "predicted_value": round(pred_val, 4),
                "interval_low": round(pred_val - margin, 4),
                "interval_high": round(pred_val + margin, 4),
                "uncertainty_std": round(residual_std, 4),
                "local_explanation": local_expl,
                "summary": f"Predicted {pred_val:,.3f} (± {margin:,.3f} 95% residual reference band)",
            }

        elif task_type == "clustering":
            centroids: dict[int, np.ndarray] = bundle["centroids"]
            if not centroids:
                raise ValueError("No cluster centroids available for inference.")
            vec = x_t[0]
            distances = {cid: float(np.linalg.norm(vec - center)) for cid, center in centroids.items()}
            nearest = min(distances, key=distances.get)
            output = {
                "task_type": "clustering",
                "model": chosen_model,
                "cluster_id": int(nearest),
                "distance_to_centroid": round(distances[nearest], 4),
                "cluster_distances": {f"Cluster {k}": round(v, 4) for k, v in sorted(distances.items())},
                "summary": f"Assigned to Cluster {nearest} (centroid distance {distances[nearest]:.3f})",
            }

        elif task_type == "anomaly_detection":
            raw_flag = int(estimator.predict(x_t)[0])
            score = float(-estimator.decision_function(x_t)[0])
            ref_scores = np.asarray(bundle.get("reference_scores", [score]), dtype=float)
            percentile = float(np.mean(ref_scores <= score) * 100)
            is_anom = raw_flag == -1
            output = {
                "task_type": "anomaly_detection",
                "model": chosen_model,
                "is_anomaly": is_anom,
                "anomaly_score": round(score, 4),
                "percentile_rank": round(percentile, 1),
                "summary": f"{'Anomaly flagged' if is_anom else 'Normal observation'} (score {score:.3f}, {percentile:.1f}th percentile)",
            }
        else:
            raise ValueError(f"Unsupported task '{task_type}'.")

    latency_ms = round((time.perf_counter() - started) * 1000, 3)
    pred_record = UniversalPrediction(
        dataset_id=dataset.dataset_id,
        run_id=run.run_id,
        model_name=chosen_model,
        task_type=task_type,
        input_features=input_features,
        prediction_output=output,
        inference_latency_ms=latency_ms,
    )
    db.add(pred_record)
    db.commit()
    db.refresh(pred_record)

    return {
        "prediction_id": pred_record.id,
        "dataset_id": dataset.dataset_id,
        "run_id": run.run_id,
        "inference_latency_ms": latency_ms,
        **output,
    }
