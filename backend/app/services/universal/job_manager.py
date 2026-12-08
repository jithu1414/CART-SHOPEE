import threading
import uuid
from typing import Any

from sqlalchemy.orm import Session, sessionmaker

from app.models.records import AuditLog, UniversalTrainingRun, UploadedDataset
from app.services.universal.profiler import profile_dataframe
from app.services.universal.recommender import recommend_algorithms
from app.services.universal.storage import load_dataset_frame
from app.services.universal.task_detector import detect_tasks
from app.services.universal.trainer import TrainingCancelledError, train_universal_models


class JobConflictError(Exception):
    """Raised when an active background AutoML job is already running for this dataset."""


PIPELINE_STEPS = [
    {"id": "dataset_validation", "label": "Dataset validation"},
    {"id": "data_profiling", "label": "Data profiling & schema"},
    {"id": "task_detection", "label": "Task detection"},
    {"id": "algorithm_selection", "label": "Algorithm recommendation"},
    {"id": "preprocessing", "label": "Cleaning & preprocessing"},
    {"id": "model_training", "label": "Model training & tuning"},
    {"id": "evaluation_comparison", "label": "Evaluation & comparison"},
    {"id": "explainability_generation", "label": "SHAP & explainability"},
    {"id": "dashboard_ready", "label": "Dashboard & report ready"},
]

_REGISTRY_LOCK = threading.RLock()
_ACTIVE_JOBS: dict[str, dict[str, Any]] = {}


def _build_progress(
    stage: str,
    percent: int,
    message: str,
    model_statuses: dict[str, str] | None = None,
    cancel_requested: bool = False,
) -> dict[str, Any]:
    step_order = [s["id"] for s in PIPELINE_STEPS]
    current_idx = step_order.index(stage) if stage in step_order else 0
    steps = []
    for idx, step in enumerate(PIPELINE_STEPS):
        if stage == "dashboard_ready" and percent >= 100:
            st = "completed"
        elif idx < current_idx:
            st = "completed"
        elif idx == current_idx:
            st = "in_progress"
        else:
            st = "pending"
        steps.append({"id": step["id"], "label": step["label"], "status": st})

    return {
        "stage": stage,
        "percent": int(max(0, min(100, percent))),
        "message": message,
        "steps": steps,
        "model_statuses": model_statuses or {},
        "cancel_requested": cancel_requested,
    }


def _update_run_progress(
    db: Session,
    dataset_id: str,
    run_id: str,
    status: str,
    stage: str,
    percent: int,
    message: str,
    model_statuses: dict[str, str] | None = None,
    cancel_requested: bool = False,
    error_message: str | None = None,
) -> None:
    progress = _build_progress(stage, percent, message, model_statuses, cancel_requested)
    with _REGISTRY_LOCK:
        entry = _ACTIVE_JOBS.get(dataset_id)
        if entry and entry["run_id"] == run_id:
            entry["progress"] = progress
            entry["status"] = status

    run = db.query(UniversalTrainingRun).filter_by(run_id=run_id).one_or_none()
    if run is not None:
        run.status = status
        run.progress_json = progress
        if error_message is not None:
            run.error_message = error_message[:980]
        db.commit()


def _resolve_task_config(
    record: UploadedDataset,
    task_type: str | None,
    target_column: str | None,
    datetime_column: str | None,
) -> tuple[str, str | None, str | None]:
    detection = record.task_detection_json or {}
    raw_task = task_type or record.active_task or detection.get("suggested_task") or "clustering"
    normalized_task = "classification" if raw_task in {"binary_classification", "multiclass_classification"} else raw_task

    resolved_target = target_column if target_column is not None else (record.target_column or detection.get("suggested_target"))
    resolved_dt = datetime_column if datetime_column is not None else (record.datetime_column or detection.get("suggested_datetime"))

    if normalized_task in {"clustering", "anomaly_detection"}:
        resolved_target = None

    if normalized_task in {"classification", "regression"} and not resolved_target:
        # Auto-pick highest confidence target candidate if one exists; otherwise fall back to unsupervised clustering
        candidates = (record.profile_json or {}).get("target_candidates") or []
        matching = [c for c in candidates if normalized_task in (c.get("suitable_tasks") or [])]
        if matching:
            resolved_target = matching[0]["column"]
        elif task_type is None:
            normalized_task = "clustering"
            resolved_target = None
        else:
            raise ValueError(f"Task '{normalized_task}' requires selecting a valid target column.")

    if normalized_task == "time_series" and (not resolved_target or not resolved_dt):
        raise ValueError("Time-series forecasting requires both a datetime column and a numeric target column.")

    return normalized_task, resolved_target, resolved_dt


def start_one_click_job(
    db: Session,
    record: UploadedDataset,
    task_type: str | None = None,
    target_column: str | None = None,
    datetime_column: str | None = None,
    excluded_columns: list[str] | None = None,
    algorithms: list[str] | None = None,
    tuning_trials: int = 2,
    forecast_horizon: int = 12,
    anomaly_label_column: str | None = None,
) -> UniversalTrainingRun:
    dataset_id = record.dataset_id
    with _REGISTRY_LOCK:
        active = _ACTIVE_JOBS.get(dataset_id)
        if active and active.get("thread") and active["thread"].is_alive():
            raise JobConflictError(
                f"An AutoML job ({active['run_id']}) is already running for dataset '{record.name}'."
            )

        in_db_active = (
            db.query(UniversalTrainingRun)
            .filter(
                UniversalTrainingRun.dataset_id == dataset_id,
                UniversalTrainingRun.status.in_(["queued", "running"]),
            )
            .first()
        )
        if in_db_active is not None:
            # Stale DB flag from interrupted process can be superseded safely if not tracked in _ACTIVE_JOBS
            in_db_active.status = "failed"
            in_db_active.error_message = "Interrupted by server reload before completion."
            db.commit()

        resolved_task, resolved_target, resolved_dt = _resolve_task_config(
            record, task_type, target_column, datetime_column
        )
        run_id = f"run_{uuid.uuid4().hex[:10]}"
        cancel_event = threading.Event()
        initial_progress = _build_progress(
            "dataset_validation",
            5,
            f"Queued One-Click AutoML for '{record.name}' ({resolved_task.replace('_', ' ')}).",
        )

        run_record = UniversalTrainingRun(
            dataset_id=dataset_id,
            run_id=run_id,
            dataset_sha256=record.sha256,
            task_type=resolved_task,
            target_column=resolved_target,
            datetime_column=resolved_dt,
            status="queued",
            progress_json=initial_progress,
            split_summary={},
            results={},
            feature_schema=[],
            manifest_path="",
        )
        db.add(run_record)
        db.commit()
        db.refresh(run_record)

        db_bind = db.get_bind()
        worker_session_factory = sessionmaker(bind=db_bind, autoflush=False, autocommit=False)

        def worker():
            worker_db = worker_session_factory()
            try:
                ds_rec = worker_db.query(UploadedDataset).filter_by(dataset_id=dataset_id).one()
                if cancel_event.is_set():
                    raise TrainingCancelledError("Cancelled before execution.")

                _update_run_progress(
                    worker_db, dataset_id, run_id, "running",
                    "dataset_validation", 8, "Validating dataset integrity and schema...",
                )
                df = load_dataset_frame(ds_rec)
                if cancel_event.is_set():
                    raise TrainingCancelledError("Cancelled after validation.")

                _update_run_progress(
                    worker_db, dataset_id, run_id, "running",
                    "data_profiling", 14, "Refreshing dataset profile and quality checks...",
                )
                profile = ds_rec.profile_json or profile_dataframe(df)
                ds_rec.profile_json = profile
                worker_db.commit()

                _update_run_progress(
                    worker_db, dataset_id, run_id, "running",
                    "task_detection", 20, f"Confirming task '{resolved_task.replace('_', ' ')}'...",
                )
                detection = detect_tasks(df, profile, resolved_target, resolved_dt)
                ds_rec.task_detection_json = detection
                worker_db.commit()

                _update_run_progress(
                    worker_db, dataset_id, run_id, "running",
                    "algorithm_selection", 24, "Selecting compatible ML algorithms...",
                )
                recommended = recommend_algorithms(resolved_task, df, profile, resolved_target)
                suitable_ids = [a["id"] for a in recommended if a["suitable"] and (algorithms and a["id"] in set(algorithms) or not algorithms and a["recommended"])]
                if not suitable_ids:
                    suitable_ids = [a["id"] for a in recommended if a["suitable"]]
                initial_model_statuses = {algo_id: "pending" for algo_id in suitable_ids}

                def on_progress(stage: str, pct: int, model_statuses: dict[str, str]):
                    msg = f"Running {stage.replace('_', ' ')}..."
                    if stage == "model_training":
                        active_models = [k for k, v in model_statuses.items() if v == "training"]
                        done_count = sum(1 for v in model_statuses.values() if v == "completed")
                        msg = (
                            f"Training {', '.join(active_models)} ({done_count}/{len(model_statuses)} complete)..."
                            if active_models
                            else f"Trained {done_count}/{len(model_statuses)} models..."
                        )
                    _update_run_progress(
                        worker_db, dataset_id, run_id, "running",
                        stage, pct, msg, model_statuses, cancel_event.is_set(),
                    )

                completed_run = train_universal_models(
                    db=worker_db,
                    record=ds_rec,
                    task_type=resolved_task,
                    target_column=resolved_target,
                    datetime_column=resolved_dt,
                    excluded_columns=excluded_columns,
                    algorithms=algorithms,
                    tuning_trials=tuning_trials,
                    forecast_horizon=forecast_horizon,
                    anomaly_label_column=anomaly_label_column,
                    run_id_override=run_id,
                    progress_callback=on_progress,
                    cancel_event=cancel_event,
                )

                final_statuses = {m["name"]: "completed" for m in (completed_run.results or {}).get("models", [])}
                _update_run_progress(
                    worker_db, dataset_id, run_id, "completed",
                    "dashboard_ready", 100,
                    f"Completed! Selected best model: {completed_run.selected_model}.",
                    final_statuses, False,
                )
                worker_db.add(AuditLog(action="universal_one_click_automl", details={
                    "dataset_id": dataset_id,
                    "run_id": run_id,
                    "task_type": completed_run.task_type,
                    "selected_model": completed_run.selected_model,
                }))
                worker_db.commit()
            except TrainingCancelledError:
                _update_run_progress(
                    worker_db, dataset_id, run_id, "cancelled",
                    "model_training", 0, "Training job cancelled safely; prior active model preserved.",
                    None, True, error_message="Cancelled by user.",
                )
            except Exception as exc:
                _update_run_progress(
                    worker_db, dataset_id, run_id, "failed",
                    "model_training", 0, f"Training failed: {exc}",
                    None, False, error_message=str(exc),
                )
            finally:
                with _REGISTRY_LOCK:
                    cur = _ACTIVE_JOBS.get(dataset_id)
                    if cur and cur["run_id"] == run_id:
                        _ACTIVE_JOBS.pop(dataset_id, None)
                worker_db.close()

        thread = threading.Thread(target=worker, name=f"automl-{run_id}", daemon=True)
        _ACTIVE_JOBS[dataset_id] = {
            "run_id": run_id,
            "cancel_event": cancel_event,
            "thread": thread,
            "progress": initial_progress,
            "status": "queued",
        }
        thread.start()

    return run_record


def serialize_job_run(run: UniversalTrainingRun) -> dict[str, Any]:
    return {
        "dataset_id": run.dataset_id,
        "run_id": run.run_id,
        "status": run.status,
        "task_type": run.task_type,
        "target_column": run.target_column,
        "datetime_column": run.datetime_column,
        "selected_model": run.selected_model,
        "error_message": run.error_message,
        "progress": run.progress_json or {},
        "created_at": run.created_at.isoformat(),
    }


def get_job_status(db: Session, dataset_id: str, run_id: str) -> dict[str, Any]:
    run = db.query(UniversalTrainingRun).filter_by(dataset_id=dataset_id, run_id=run_id).one_or_none()
    if run is None:
        raise KeyError(f"Training run '{run_id}' not found for dataset '{dataset_id}'.")
    payload = serialize_job_run(run)
    with _REGISTRY_LOCK:
        active = _ACTIVE_JOBS.get(dataset_id)
        if active and active["run_id"] == run_id:
            payload["progress"] = active.get("progress") or payload["progress"]
    return payload


def get_latest_job(db: Session, dataset_id: str) -> dict[str, Any] | None:
    run = (
        db.query(UniversalTrainingRun)
        .filter_by(dataset_id=dataset_id)
        .order_by(UniversalTrainingRun.created_at.desc())
        .first()
    )
    if run is None:
        return None
    return get_job_status(db, dataset_id, run.run_id)


def cancel_job(db: Session, dataset_id: str, run_id: str) -> dict[str, Any]:
    run = db.query(UniversalTrainingRun).filter_by(dataset_id=dataset_id, run_id=run_id).one_or_none()
    if run is None:
        raise KeyError(f"Training run '{run_id}' not found for dataset '{dataset_id}'.")

    found_active = False
    prog_update = None
    with _REGISTRY_LOCK:
        active = _ACTIVE_JOBS.get(dataset_id)
        if active and active["run_id"] == run_id:
            active["cancel_event"].set()
            prog_update = dict(active.get("progress") or run.progress_json or {})
            prog_update["cancel_requested"] = True
            prog_update["message"] = "Cancellation requested — stopping safely..."
            active["progress"] = prog_update
            found_active = True

    if found_active and prog_update is not None:
        run.progress_json = prog_update
        db.commit()
        return get_job_status(db, dataset_id, run_id)

    if run.status in {"queued", "running"}:
        run.status = "cancelled"
        run.error_message = "Cancelled by user."
        prog = dict(run.progress_json or {})
        prog["cancel_requested"] = True
        prog["message"] = "Job cancelled."
        run.progress_json = prog
        db.commit()
    return serialize_job_run(run)
