import json
import logging
from typing import Any

from fastapi import APIRouter, Depends, File, Form, HTTPException, Query, Response, UploadFile
from pydantic import BaseModel, Field
from sqlalchemy.orm import Session

from app.db import get_db
from app.models.records import AuditLog, UniversalPrediction, UniversalTrainingRun, UploadedDataset
from app.services.universal.dashboard_generator import _build_score_explanation, build_dynamic_dashboard
from app.services.universal.job_manager import (
    JobConflictError,
    cancel_job,
    get_job_status,
    get_latest_job,
    start_one_click_job,
)
from app.services.universal.predictor import predict_universal
from app.services.universal.recommender import recommend_algorithms
from app.services.universal.storage import (
    delete_dataset,
    get_dataset_preview,
    get_dataset_record,
    list_datasets,
    load_dataset_frame,
    save_uploaded_dataset,
)
from app.services.universal.task_detector import detect_tasks
from app.services.universal.trainer import train_universal_models

logger = logging.getLogger("cartsense.universal")
router = APIRouter(prefix="/api/datasets", tags=["universal-datasets"])


class TaskAnalyzeRequest(BaseModel):
    task_type: str | None = None
    target_column: str | None = None
    datetime_column: str | None = None


class UniversalTrainRequest(BaseModel):
    task_type: str
    target_column: str | None = None
    datetime_column: str | None = None
    excluded_columns: list[str] | None = None
    algorithms: list[str] | None = None
    tuning_trials: int = Field(default=2, ge=1, le=10)
    forecast_horizon: int = Field(default=12, ge=1, le=60)
    anomaly_label_column: str | None = None


class UniversalPredictRequest(BaseModel):
    model: str | None = None
    features: dict[str, Any] = Field(default_factory=dict)


class DatasetPatchRequest(BaseModel):
    name: str | None = None
    active_task: str | None = None
    target_column: str | None = None
    datetime_column: str | None = None
    excluded_columns: list[str] | None = None


class OneClickAutoMLRequest(BaseModel):
    task_type: str | None = None
    target_column: str | None = None
    datetime_column: str | None = None
    excluded_columns: list[str] | None = None
    algorithms: list[str] | None = None
    tuning_trials: int = Field(default=2, ge=1, le=10)
    forecast_horizon: int = Field(default=12, ge=1, le=60)
    anomaly_label_column: str | None = None


def _record_meta(record) -> dict[str, Any]:
    return {
        "dataset_id": record.dataset_id,
        "name": record.name,
        "original_filename": record.original_filename,
        "file_format": record.file_format,
        "file_size_bytes": record.file_size_bytes,
        "sha256": record.sha256,
        "row_count": record.row_count,
        "column_count": record.column_count,
        "sheet_name": record.sheet_name,
        "available_sheets": (record.config_json or {}).get("available_sheets", []),
        "active_task": record.active_task,
        "target_column": record.target_column,
        "datetime_column": record.datetime_column,
        "excluded_columns": record.excluded_columns or [],
        "active_run_id": record.active_run_id,
        "created_at": record.created_at.isoformat(),
    }


def _latest_run_dict(db: Session, dataset_id: str) -> tuple[UniversalTrainingRun | None, dict[str, Any] | None]:
    record = db.query(UploadedDataset).filter_by(dataset_id=dataset_id).one_or_none()
    run = None
    if record and record.active_run_id:
        run = (
            db.query(UniversalTrainingRun)
            .filter_by(dataset_id=dataset_id, run_id=record.active_run_id, status="completed")
            .one_or_none()
        )
    if run is None:
        run = (
            db.query(UniversalTrainingRun)
            .filter_by(dataset_id=dataset_id, status="completed")
            .order_by(UniversalTrainingRun.created_at.desc())
            .first()
        )
    if not run:
        return None, None
    return run, {
        "run_id": run.run_id,
        "task_type": run.task_type,
        "target_column": run.target_column,
        "datetime_column": run.datetime_column,
        "selected_model": run.selected_model,
        "status": run.status,
        "split_summary": run.split_summary,
        "results": run.results,
        "feature_schema": run.feature_schema,
        "created_at": run.created_at.isoformat(),
    }


@router.get("")
def get_datasets(db: Session = Depends(get_db)):
    return {"datasets": list_datasets(db)}


@router.post("/upload")
async def upload_dataset(
    file: UploadFile = File(...),
    name: str | None = Form(default=None),
    sheet_name: str | None = Form(default=None),
    db: Session = Depends(get_db),
):
    content = await file.read()
    try:
        record = save_uploaded_dataset(db, content, file.filename or "", name, sheet_name)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except Exception as exc:
        logger.exception("Dataset upload failed")
        raise HTTPException(status_code=500, detail="Failed to parse uploaded dataset.") from exc

    db.add(AuditLog(action="universal_dataset_upload", details={
        "dataset_id": record.dataset_id,
        "filename": record.original_filename,
        "rows": record.row_count,
        "columns": record.column_count,
    }))
    db.commit()

    df = load_dataset_frame(record)
    suggested_task = record.active_task
    recommendations = (
        recommend_algorithms(suggested_task, df, record.profile_json, record.target_column)
        if suggested_task else []
    )
    return {
        "dataset": _record_meta(record),
        "profile": record.profile_json,
        "task_detection": record.task_detection_json,
        "recommended_algorithms": recommendations,
        "preview": get_dataset_preview(record, limit=25),
    }


@router.get("/{dataset_id}")
def get_dataset_detail(dataset_id: str, db: Session = Depends(get_db)):
    try:
        record = get_dataset_record(db, dataset_id)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    df = load_dataset_frame(record)
    _, run_dict = _latest_run_dict(db, dataset_id)
    task = record.active_task or record.task_detection_json.get("suggested_task")
    recommendations = recommend_algorithms(task, df, record.profile_json, record.target_column) if task else []
    return {
        "dataset": _record_meta(record),
        "profile": record.profile_json,
        "task_detection": record.task_detection_json,
        "recommended_algorithms": recommendations,
        "latest_run": run_dict,
    }


@router.patch("/{dataset_id}")
def patch_dataset(dataset_id: str, request: DatasetPatchRequest, db: Session = Depends(get_db)):
    try:
        record = get_dataset_record(db, dataset_id)
        df = load_dataset_frame(record)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc

    if request.name is not None:
        cleaned = request.name.strip()[:160]
        if not cleaned:
            raise HTTPException(status_code=422, detail="Dataset name cannot be empty.")
        record.name = cleaned

    valid_cols = set(df.columns.astype(str))
    if request.target_column is not None:
        if request.target_column and request.target_column not in valid_cols:
            raise HTTPException(status_code=422, detail=f"Target column '{request.target_column}' not found.")
        record.target_column = request.target_column or None

    if request.datetime_column is not None:
        if request.datetime_column and request.datetime_column not in valid_cols:
            raise HTTPException(status_code=422, detail=f"Datetime column '{request.datetime_column}' not found.")
        record.datetime_column = request.datetime_column or None

    if request.excluded_columns is not None:
        record.excluded_columns = [c for c in request.excluded_columns if c in valid_cols]

    if request.active_task is not None:
        norm = "classification" if request.active_task in {"binary_classification", "multiclass_classification"} else request.active_task
        record.active_task = norm or None

    detection = detect_tasks(df, record.profile_json, record.target_column, record.datetime_column)
    record.task_detection_json = detection
    db.commit()
    db.refresh(record)

    task = record.active_task or detection.get("suggested_task")
    recommendations = recommend_algorithms(task, df, record.profile_json, record.target_column) if task else []
    return {
        "dataset": _record_meta(record),
        "profile": record.profile_json,
        "task_detection": detection,
        "recommended_algorithms": recommendations,
    }


@router.get("/{dataset_id}/preview")
def dataset_preview(dataset_id: str, limit: int = Query(default=50, ge=1, le=200), db: Session = Depends(get_db)):
    try:
        record = get_dataset_record(db, dataset_id)
        return get_dataset_preview(record, limit=limit)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@router.get("/{dataset_id}/profile")
def dataset_profile(dataset_id: str, db: Session = Depends(get_db)):
    try:
        record = get_dataset_record(db, dataset_id)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    return {"dataset": _record_meta(record), "profile": record.profile_json}


@router.post("/{dataset_id}/tasks/analyze")
def analyze_dataset_tasks(dataset_id: str, request: TaskAnalyzeRequest, db: Session = Depends(get_db)):
    try:
        record = get_dataset_record(db, dataset_id)
        df = load_dataset_frame(record)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc

    detection = detect_tasks(df, record.profile_json, request.target_column, request.datetime_column)
    chosen_task = request.task_type or detection.get("suggested_task")
    effective_target = request.target_column if request.target_column is not None else detection.get("suggested_target")
    try:
        recommendations = recommend_algorithms(chosen_task, df, record.profile_json, effective_target) if chosen_task else []
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc

    return {
        "task_detection": detection,
        "selected_task": chosen_task,
        "target_column": effective_target,
        "datetime_column": request.datetime_column or detection.get("suggested_datetime"),
        "recommended_algorithms": recommendations,
    }


@router.post("/{dataset_id}/train")
def train_dataset_models(dataset_id: str, request: UniversalTrainRequest, db: Session = Depends(get_db)):
    try:
        record = get_dataset_record(db, dataset_id)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc

    try:
        run = train_universal_models(
            db=db,
            record=record,
            task_type=request.task_type,
            target_column=request.target_column,
            datetime_column=request.datetime_column,
            excluded_columns=request.excluded_columns,
            algorithms=request.algorithms,
            tuning_trials=request.tuning_trials,
            forecast_horizon=request.forecast_horizon,
            anomaly_label_column=request.anomaly_label_column,
        )
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except Exception as exc:
        logger.exception("Universal training failed for dataset %s", dataset_id)
        raise HTTPException(status_code=500, detail=f"Training failed: {exc}") from exc

    db.add(AuditLog(action="universal_model_training", details={
        "dataset_id": dataset_id,
        "run_id": run.run_id,
        "task_type": run.task_type,
        "selected_model": run.selected_model,
    }))
    db.commit()

    _, run_dict = _latest_run_dict(db, dataset_id)
    return {"dataset": _record_meta(record), "run": run_dict}


@router.post("/{dataset_id}/analyze-train", status_code=202)
def one_click_analyze_and_train(
    dataset_id: str,
    request: OneClickAutoMLRequest | None = None,
    db: Session = Depends(get_db),
):
    payload = request or OneClickAutoMLRequest()
    try:
        record = get_dataset_record(db, dataset_id)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc

    try:
        run = start_one_click_job(
            db=db,
            record=record,
            task_type=payload.task_type,
            target_column=payload.target_column,
            datetime_column=payload.datetime_column,
            excluded_columns=payload.excluded_columns,
            algorithms=payload.algorithms,
            tuning_trials=payload.tuning_trials,
            forecast_horizon=payload.forecast_horizon,
            anomaly_label_column=payload.anomaly_label_column,
        )
    except JobConflictError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc

    return {
        "dataset_id": dataset_id,
        "run_id": run.run_id,
        "status": run.status,
        "task_type": run.task_type,
        "target_column": run.target_column,
        "datetime_column": run.datetime_column,
        "progress": run.progress_json or {},
    }


@router.get("/{dataset_id}/jobs/latest")
def get_latest_dataset_job(dataset_id: str, db: Session = Depends(get_db)):
    try:
        get_dataset_record(db, dataset_id)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    job = get_latest_job(db, dataset_id)
    return {"job": job}


@router.get("/{dataset_id}/jobs/{run_id}")
def get_dataset_job_status(dataset_id: str, run_id: str, db: Session = Depends(get_db)):
    try:
        get_dataset_record(db, dataset_id)
        return get_job_status(db, dataset_id, run_id)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@router.post("/{dataset_id}/jobs/{run_id}/cancel")
def cancel_dataset_job(dataset_id: str, run_id: str, db: Session = Depends(get_db)):
    try:
        get_dataset_record(db, dataset_id)
        return cancel_job(db, dataset_id, run_id)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@router.get("/{dataset_id}/runs")
def list_dataset_training_runs(dataset_id: str, db: Session = Depends(get_db)):
    try:
        record = get_dataset_record(db, dataset_id)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    rows = (
        db.query(UniversalTrainingRun)
        .filter_by(dataset_id=dataset_id)
        .order_by(UniversalTrainingRun.created_at.desc())
        .all()
    )
    return {
        "dataset_id": dataset_id,
        "active_run_id": record.active_run_id,
        "runs": [
            {
                "run_id": r.run_id,
                "is_active": r.run_id == record.active_run_id,
                "status": r.status,
                "task_type": r.task_type,
                "target_column": r.target_column,
                "datetime_column": r.datetime_column,
                "selected_model": r.selected_model,
                "dataset_sha256": r.dataset_sha256,
                "error_message": r.error_message,
                "progress": r.progress_json or {},
                "split_summary": r.split_summary or {},
                "models_summary": [
                    {
                        "name": m.get("name"),
                        "label": m.get("label"),
                        "selection_score": m.get("selection_score"),
                        "metrics": {
                            k: v for k, v in (m.get("metrics") or {}).items()
                            if k not in {"forecast_series", "future_forecast", "pca_points", "residual_analysis"}
                        },
                    }
                    for m in (r.results or {}).get("models", [])
                ],
                "created_at": r.created_at.isoformat(),
            }
            for r in rows
        ],
    }


@router.get("/{dataset_id}/explain")
def get_dataset_explainability(dataset_id: str, db: Session = Depends(get_db)):
    try:
        get_dataset_record(db, dataset_id)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc

    run, run_dict = _latest_run_dict(db, dataset_id)
    if not run or not run_dict:
        raise HTTPException(status_code=422, detail="No completed training run exists for this dataset yet.")

    results = run_dict.get("results") or {}
    models_list = results.get("models", [])
    best = next((m for m in models_list if m["name"] == run.selected_model), models_list[0] if models_list else None)
    return {
        "dataset_id": dataset_id,
        "run_id": run.run_id,
        "task_type": run.task_type,
        "selected_model": run.selected_model,
        "feature_importance": best.get("feature_importance", []) if best else [],
        "explainability": results.get("explainability", {}),
        "score_explanation": _build_score_explanation(run.task_type, best, results.get("selection_basis")),
        "residual_analysis": (best or {}).get("metrics", {}).get("residual_analysis"),
    }


@router.get("/{dataset_id}/dashboard")
def dataset_dashboard(dataset_id: str, db: Session = Depends(get_db)):
    try:
        record = get_dataset_record(db, dataset_id)
        df = load_dataset_frame(record)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc

    _, run_dict = _latest_run_dict(db, dataset_id)
    preds = (
        db.query(UniversalPrediction)
        .filter_by(dataset_id=dataset_id)
        .order_by(UniversalPrediction.created_at.desc())
        .limit(10)
        .all()
    )
    recent_preds = [
        {
            "id": p.id,
            "model": p.model_name,
            "task_type": p.task_type,
            "output": p.prediction_output,
            "latency_ms": p.inference_latency_ms,
            "created_at": p.created_at.isoformat(),
        }
        for p in preds
    ]
    return build_dynamic_dashboard(df, _record_meta(record), record.profile_json, record.task_detection_json, run_dict, recent_preds)


@router.post("/{dataset_id}/predict")
def predict_for_dataset(dataset_id: str, request: UniversalPredictRequest, db: Session = Depends(get_db)):
    try:
        record = get_dataset_record(db, dataset_id)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc

    run, _ = _latest_run_dict(db, dataset_id)
    if run is None:
        raise HTTPException(status_code=422, detail="Train models for this dataset before running predictions.")

    try:
        return predict_universal(db, record, run, request.features, request.model)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except FileNotFoundError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc


@router.get("/{dataset_id}/predictions")
def list_dataset_predictions(dataset_id: str, db: Session = Depends(get_db)):
    try:
        get_dataset_record(db, dataset_id)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    rows = (
        db.query(UniversalPrediction)
        .filter_by(dataset_id=dataset_id)
        .order_by(UniversalPrediction.created_at.desc())
        .limit(20)
        .all()
    )
    return {
        "predictions": [
            {
                "id": row.id,
                "model": row.model_name,
                "task_type": row.task_type,
                "input_features": row.input_features,
                "output": row.prediction_output,
                "latency_ms": row.inference_latency_ms,
                "created_at": row.created_at.isoformat(),
            }
            for row in rows
        ]
    }


@router.get("/{dataset_id}/report")
def export_dataset_report(dataset_id: str, db: Session = Depends(get_db)):
    dashboard = dataset_dashboard(dataset_id, db)
    record = get_dataset_record(db, dataset_id)
    report = {
        "dataset": _record_meta(record),
        "profile": record.profile_json,
        "task_detection": record.task_detection_json,
        "dashboard": dashboard,
    }
    return Response(
        content=json.dumps(report, indent=2, default=str),
        media_type="application/json",
        headers={"Content-Disposition": f'attachment; filename="{record.name}-intelligence-report.json"'},
    )


@router.delete("/{dataset_id}")
def remove_dataset(dataset_id: str, db: Session = Depends(get_db)):
    try:
        delete_dataset(db, dataset_id)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    db.add(AuditLog(action="universal_dataset_deleted", details={"dataset_id": dataset_id}))
    db.commit()
    return {"deleted": True, "dataset_id": dataset_id}
