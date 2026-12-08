import json
import logging
import math
import time
from datetime import datetime, timezone

from fastapi import APIRouter, Body, Depends, HTTPException, Query, Response
from sqlalchemy.orm import Session

from app.core.config import ABANDONMENT_HIGH_RISK, ABANDONMENT_LOW_RISK, ARTIFACT_DIR
from app.db import get_db
from app.models import (
    AuditLog,
    ModelMetric,
    ModelVersion,
    NudgeExperiment,
    NudgeScenario,
    Prediction,
    PredictionExplanation,
    ThresholdExperiment,
    TrainingRun,
)
from app.schemas.api import (
    ABTestRequest,
    ExplainRequest,
    HealthResponse,
    ModelsResponse,
    NudgeOptimizationRequest,
    NudgeOptimizationResponse,
    PredictionRequest,
    PredictionResponse,
    TrainingRequest,
)
from app.services import data
from app.services.explain import explain, explain_global
from app.services.training import (
    available_models,
    monitoring_status,
    optimize_nudge,
    predict_probability,
    train_models,
)

logger = logging.getLogger("cartsense.api")
router = APIRouter()
STARTED_AT = time.time()
REQUESTS = {"total": 0, "errors": 0, "latencies_ms": []}
DATASET_VERSION = "synthetic-cart-v1"


def _selected_model(requested):
    models = available_models()
    model_name = requested or models["selected_model"]
    if not models["trained"] or not model_name:
        raise HTTPException(
            status_code=503,
            detail="Synthetic-cart model artifacts are unavailable. Add the requested CSV and train the models.",
        )
    return model_name, models


def _dataset_call(operation):
    try:
        return operation()
    except FileNotFoundError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc


@router.get("/health")
@router.get("/api/health", response_model=HealthResponse)
def health() -> dict:
    dataset_available = data.DATA_PATH.is_file()
    return {
        "status": "ok" if dataset_available else "dataset_missing",
        "dataset_available": dataset_available,
        "dataset_type": "synthetic",
        "target": data.TARGET,
        "models_trained": available_models()["trained"],
        "dataset_path": str(data.DATA_PATH),
    }


@router.get("/metrics")
def metrics(db: Session = Depends(get_db)):
    latencies = REQUESTS["latencies_ms"]
    return {
        "uptime_seconds": round(time.time() - STARTED_AT, 2),
        "request_count": REQUESTS["total"],
        "error_count": REQUESTS["errors"],
        "error_rate": REQUESTS["errors"] / REQUESTS["total"] if REQUESTS["total"] else 0,
        "average_latency_ms": round(sum(latencies) / len(latencies), 2) if latencies else 0,
        "prediction_count": db.query(Prediction).filter_by(dataset_version=DATASET_VERSION).count(),
        "model_count": db.query(ModelVersion).count(),
    }


@router.get("/api/dashboard/summary")
@router.get("/analytics/overview")
def dashboard_summary(db: Session = Depends(get_db)):
    summary = _dataset_call(data.overview)
    models = available_models()
    predictions = db.query(Prediction).filter_by(dataset_version=DATASET_VERSION)
    high_risk_count = predictions.filter(Prediction.abandonment_probability >= ABANDONMENT_HIGH_RISK).count()
    latest_scenario = db.query(NudgeScenario).order_by(NudgeScenario.created_at.desc()).first()
    summary.update({
        "high_risk_sessions": high_risk_count,
        "potential_nudge_opportunities": high_risk_count,
        "estimated_profit_inr": latest_scenario.estimated_profit if latest_scenario else None,
        "model_trained": models["trained"],
        "model_metrics": (
            next((item["metrics"] for item in models["models"] if item["name"] == models["selected_model"]), None)
            if models["trained"] else None
        ),
        "prediction_count": predictions.count(),
        "risk_cutoffs": {"low_below": ABANDONMENT_LOW_RISK, "high_at_or_above": ABANDONMENT_HIGH_RISK},
    })
    return summary


@router.get("/api/dataset/overview")
def dataset_overview():
    return _dataset_call(data.overview)


@router.get("/api/dataset/columns")
def dataset_columns():
    return _dataset_call(data.dataset_columns)


@router.get("/api/simulator/defaults")
def simulator_defaults():
    return _dataset_call(lambda: {"features": data.simulator_defaults()})


@router.get("/api/eda/summary")
def eda_summary():
    return _dataset_call(data.eda_summary)


@router.get("/api/eda/charts")
def eda_charts():
    return _dataset_call(data.eda_charts)


@router.get("/api/eda/report")
def eda_report():
    result = _dataset_call(lambda: {
        "dataset": data.eda_summary(),
        "charts": data.eda_charts(),
        "features": data.feature_analytics(),
    })
    return Response(
        content=json.dumps(result, indent=2, default=str),
        media_type="application/json",
        headers={"Content-Disposition": 'attachment; filename="cartsense-synthetic-eda.json"'},
    )


@router.get("/analytics/target-distribution")
def target_distribution():
    return _dataset_call(data.target_distribution)


@router.get("/analytics/features")
def feature_analytics():
    return _dataset_call(data.feature_analytics)


@router.get("/analytics/recent-predictions")
def recent_predictions(db: Session = Depends(get_db)):
    rows = (
        db.query(Prediction)
        .filter_by(dataset_version=DATASET_VERSION)
        .order_by(Prediction.created_at.desc())
        .limit(10)
        .all()
    )
    return {
        "high_risk_cutoff": ABANDONMENT_HIGH_RISK,
        "high_risk_count": db.query(Prediction)
        .filter(
            Prediction.dataset_version == DATASET_VERSION,
            Prediction.abandonment_probability >= ABANDONMENT_HIGH_RISK,
        ).count(),
        "risk_distribution": {
            "low": db.query(Prediction).filter(
                Prediction.dataset_version == DATASET_VERSION,
                Prediction.abandonment_probability < ABANDONMENT_LOW_RISK,
            ).count(),
            "medium": db.query(Prediction).filter(
                Prediction.dataset_version == DATASET_VERSION,
                Prediction.abandonment_probability >= ABANDONMENT_LOW_RISK,
                Prediction.abandonment_probability < ABANDONMENT_HIGH_RISK,
            ).count(),
            "high": db.query(Prediction).filter(
                Prediction.dataset_version == DATASET_VERSION,
                Prediction.abandonment_probability >= ABANDONMENT_HIGH_RISK,
            ).count(),
        },
        "predictions": [
            {
                "id": row.id,
                "model": row.model_name,
                "abandonment_probability": row.abandonment_probability,
                "risk_category": (
                    "high" if row.abandonment_probability >= ABANDONMENT_HIGH_RISK
                    else "medium" if row.abandonment_probability >= ABANDONMENT_LOW_RISK
                    else "low"
                ),
                "predicted_cart_abandoned": row.predicted_cart_abandoned,
                "created_at": row.created_at.isoformat(),
            }
            for row in rows
        ],
    }


@router.get("/analytics/report")
def analytics_report():
    result = {
        "dataset": data.eda_summary(),
        "charts": data.eda_charts(),
        "features": data.feature_analytics(),
    }
    return Response(
        content=json.dumps(result, indent=2, default=str),
        media_type="application/json",
        headers={"Content-Disposition": 'attachment; filename="cartsense-synthetic-eda.json"'},
    )


@router.get("/models")
@router.get("/api/models", response_model=ModelsResponse)
@router.get("/api/models/compare", response_model=ModelsResponse)
def get_models():
    return available_models()


@router.post("/models/train")
@router.post("/api/models/train", response_model=ModelsResponse)
def train(request: TrainingRequest = Body(default=TrainingRequest()), db: Session = Depends(get_db)):
    started_at = datetime.now(timezone.utc)
    run = TrainingRun(
        status="running",
        started_at=started_at,
        dataset_rows=0,
        split_strategy="chronological 70/15/15 with customer-purged validation",
    )
    db.add(run)
    db.commit()
    try:
        result = train_models(tuning_trials=request.tuning_trials)
    except FileNotFoundError as exc:
        run.status = "failed"
        run.completed_at = datetime.now(timezone.utc)
        db.commit()
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except (ValueError, RuntimeError, ImportError) as exc:
        run.status = "failed"
        run.completed_at = datetime.now(timezone.utc)
        db.commit()
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except Exception as exc:
        run.status = "failed"
        run.completed_at = datetime.now(timezone.utc)
        db.commit()
        logger.exception("Model training failed")
        raise HTTPException(status_code=500, detail="Model training failed; see backend logs.") from exc

    run.status = "completed"
    run.completed_at = datetime.now(timezone.utc)
    run.dataset_rows = result["rows_after_deduplication"]
    run.split_strategy = result["split"]["strategy"][:240]
    for model_result in result["results"]:
        db.add(ModelMetric(model_name=model_result["name"], training_run_id=run.id, metrics=model_result["metrics"]))
        version = db.query(ModelVersion).filter_by(name=model_result["name"]).one_or_none()
        artifact = str(ARTIFACT_DIR / f"{model_result['name']}.joblib")
        if version is None:
            db.add(ModelVersion(name=model_result["name"], artifact_path=artifact))
        else:
            version.artifact_path = artifact
    db.add(AuditLog(action="synthetic_model_training", details={
        "models": len(result["results"]),
        "dataset_rows": result["rows_after_deduplication"],
        "dataset_sha256": result["dataset_sha256"],
    }))
    db.commit()
    return available_models()


@router.post("/predict")
@router.post("/api/predict", response_model=PredictionResponse)
def predict(request: PredictionRequest, db: Session = Depends(get_db)) -> dict:
    model_name, models = _selected_model(request.model)
    started = time.perf_counter()
    try:
        probability = predict_probability(model_name, request.features.model_dump())
    except FileNotFoundError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    latency_ms = (time.perf_counter() - started) * 1000
    model_result = next(item for item in models["models"] if item["name"] == model_name)
    threshold = model_result["metrics"]["threshold"]
    risk_category = (
        "high" if probability >= ABANDONMENT_HIGH_RISK
        else "medium" if probability >= ABANDONMENT_LOW_RISK
        else "low"
    )
    abandoned = probability >= threshold
    record = Prediction(
        model_name=model_name,
        purchase_probability=1 - probability,
        no_purchase_risk=probability,
        predicted_purchase=not abandoned,
        input_features=request.features.model_dump(mode="json"),
        abandonment_probability=probability,
        predicted_cart_abandoned=abandoned,
        inference_latency_ms=latency_ms,
        dataset_version=DATASET_VERSION,
    )
    db.add(record)
    db.commit()
    db.refresh(record)
    db.add(AuditLog(action="synthetic_cart_prediction", details={
        "prediction_id": record.id, "model": model_name, "risk_category": risk_category,
    }))
    db.commit()
    return {
        "prediction_id": record.id,
        "model": model_name,
        "abandonment_probability": probability,
        "risk_category": risk_category,
        "predicted_cart_abandoned": abandoned,
        "decision_threshold": threshold,
        "recommended_next_action": (
            "Consider nudge eligibility; response is unproven and should be tested."
            if abandoned else "No nudge indicated by the selected model threshold."
        ),
        "inference_latency_ms": latency_ms,
        "synthetic_data_warning": "Prediction is based on synthetic data and is not evidence of real customer behavior.",
    }


@router.post("/optimization/profit")
@router.post("/api/nudge/optimize", response_model=NudgeOptimizationResponse)
def optimize_nudges(request: NudgeOptimizationRequest, db: Session = Depends(get_db)) -> dict:
    model_name, _ = _selected_model(request.model)
    try:
        result = optimize_nudge(
            model_name, request.recovery_rate, request.nudge_cost,
            request.recovered_order_margin, request.threshold,
        )
    except (FileNotFoundError, ValueError) as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    db.add(NudgeScenario(
        threshold=result["threshold"],
        recovery_rate=request.recovery_rate,
        estimated_profit=result["estimated_profit"],
    ))
    db.add(ThresholdExperiment(
        model_name=model_name,
        threshold=result["threshold"],
        recovery_rate=request.recovery_rate,
        estimated_profit=result["estimated_profit"],
    ))
    db.commit()
    return result


@router.get("/optimization/thresholds")
def thresholds(
    recovery_rate: float = Query(ge=0, le=1),
    nudge_cost: float = Query(default=30, ge=0),
    recovered_order_margin: float = Query(default=80, ge=0),
    model: str | None = None,
):
    model_name, _ = _selected_model(model)
    try:
        result = optimize_nudge(model_name, recovery_rate, nudge_cost, recovered_order_margin)
    except (FileNotFoundError, ValueError) as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    return result


@router.get("/api/shap/global")
def shap_global(model: str | None = None):
    model_name, _ = _selected_model(model)
    try:
        result = explain_global(model_name)
    except (FileNotFoundError, ValueError, ImportError) as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    return result


@router.post("/api/shap/explain")
def shap_explain(request: ExplainRequest):
    model_name, _ = _selected_model(request.model)
    try:
        return {
            "model": model_name,
            **explain(model_name, request.features.model_dump()),
        }
    except (FileNotFoundError, ValueError, ImportError) as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc


@router.get("/explain/{prediction_id}")
def explain_prediction(prediction_id: int, db: Session = Depends(get_db)):
    record = db.get(Prediction, prediction_id)
    if record is None or record.dataset_version != DATASET_VERSION:
        raise HTTPException(status_code=404, detail="Synthetic-cart prediction not found.")
    try:
        result = explain(record.model_name, record.input_features)
    except (FileNotFoundError, ValueError, ImportError) as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    if result["available"]:
        saved = db.query(PredictionExplanation).filter_by(prediction_id=record.id).one_or_none()
        if saved is None:
            db.add(PredictionExplanation(
                prediction_id=record.id,
                method=result["method"],
                contributions=result["contributions"],
            ))
        else:
            saved.method = result["method"]
            saved.contributions = result["contributions"]
        db.commit()
    return {
        "prediction_id": record.id,
        "model": record.model_name,
        "abandonment_probability": record.abandonment_probability,
        **result,
    }


@router.get("/api/monitoring/status")
def get_monitoring_status(db: Session = Depends(get_db)):
    predictions = (
        db.query(Prediction)
        .filter_by(dataset_version=DATASET_VERSION)
        .order_by(Prediction.created_at.desc())
        .limit(1000)
        .all()
    )
    status = monitoring_status([row.input_features for row in predictions])
    if status["trained"]:
        latencies = [row.inference_latency_ms for row in predictions if row.inference_latency_ms is not None]
        status.update({
            "prediction_volume": db.query(Prediction).filter_by(dataset_version=DATASET_VERSION).count(),
            "recent_prediction_sample_size": len(predictions),
            "average_inference_latency_ms": sum(latencies) / len(latencies) if latencies else None,
            "risk_distribution": {
                "low": sum(row.abandonment_probability < ABANDONMENT_LOW_RISK for row in predictions if row.abandonment_probability is not None),
                "medium": sum(ABANDONMENT_LOW_RISK <= row.abandonment_probability < ABANDONMENT_HIGH_RISK for row in predictions if row.abandonment_probability is not None),
                "high": sum(row.abandonment_probability >= ABANDONMENT_HIGH_RISK for row in predictions if row.abandonment_probability is not None),
            },
            "drift_note": (
                "Feature PSI requires a representative post-training sample; current simulator submissions "
                "are not treated as a representative production stream."
            ),
            "monitoring_data_is_simulated": False,
        })
    return status


@router.post("/experiments/nudges/evaluate")
def evaluate_nudge_experiment(request: ABTestRequest, db: Session = Depends(get_db)):
    control_rate = request.control_purchases / request.control_sessions
    treatment_rate = request.treatment_purchases / request.treatment_sessions
    uplift = treatment_rate - control_rate
    standard_error = math.sqrt(
        control_rate * (1 - control_rate) / request.control_sessions
        + treatment_rate * (1 - treatment_rate) / request.treatment_sessions
    )
    z_score = uplift / standard_error if standard_error else 0
    p_value = math.erfc(abs(z_score) / math.sqrt(2))
    incremental_profit = (
        uplift * request.treatment_sessions * request.recovered_order_margin
        - request.treatment_sessions * request.nudge_cost
    )
    record = NudgeExperiment(
        control_sessions=request.control_sessions,
        control_purchases=request.control_purchases,
        treatment_sessions=request.treatment_sessions,
        treatment_purchases=request.treatment_purchases,
        incremental_profit=incremental_profit,
    )
    db.add(record)
    db.flush()
    db.add(AuditLog(action="randomized_nudge_experiment", details={"experiment_id": record.id}))
    db.commit()
    return {
        "experiment_id": record.id,
        "control_purchase_rate": control_rate,
        "treatment_purchase_rate": treatment_rate,
        "absolute_uplift": uplift,
        "two_sided_p_value_approx": p_value,
        "estimated_incremental_profit": round(incremental_profit, 2),
        "randomized_assignment_required": True,
        "interpretation": "Only randomized assignments with comparable outcome windows support causal interpretation.",
    }
