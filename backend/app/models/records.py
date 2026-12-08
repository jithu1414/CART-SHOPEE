from datetime import datetime, timezone

from sqlalchemy import Boolean, DateTime, Float, ForeignKey, Integer, JSON, String
from sqlalchemy.orm import Mapped, mapped_column

from app.db import Base


def utc_now():
    return datetime.now(timezone.utc)


class TrainingRun(Base):
    __tablename__ = "training_runs"

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    status: Mapped[str] = mapped_column(String(24), default="completed")
    started_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utc_now)
    completed_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    dataset_rows: Mapped[int] = mapped_column(Integer)
    split_strategy: Mapped[str] = mapped_column(String(240), default="chronological holdout")


class User(Base):
    __tablename__ = "users"

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    email: Mapped[str] = mapped_column(String(320), unique=True, index=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utc_now)


class ShoppingSession(Base):
    __tablename__ = "shopping_sessions"

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utc_now)
    features: Mapped[dict] = mapped_column(JSON)
    recorded_purchase: Mapped[bool | None] = mapped_column(Boolean)
    cart_abandoned: Mapped[bool | None] = mapped_column(Boolean)


class ModelVersion(Base):
    __tablename__ = "model_versions"

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    name: Mapped[str] = mapped_column(String(40), unique=True)
    artifact_path: Mapped[str] = mapped_column(String(500))
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utc_now)


class ModelMetric(Base):
    __tablename__ = "model_metrics"

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    model_name: Mapped[str] = mapped_column(String(40), index=True)
    training_run_id: Mapped[int | None] = mapped_column(ForeignKey("training_runs.id"))
    metrics: Mapped[dict] = mapped_column(JSON)


class Prediction(Base):
    __tablename__ = "predictions"

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    model_name: Mapped[str] = mapped_column(String(40), index=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utc_now)
    purchase_probability: Mapped[float] = mapped_column(Float)
    no_purchase_risk: Mapped[float] = mapped_column(Float)
    predicted_purchase: Mapped[bool] = mapped_column()
    input_features: Mapped[dict] = mapped_column(JSON)
    abandonment_probability: Mapped[float | None] = mapped_column(Float, nullable=True)
    predicted_cart_abandoned: Mapped[bool | None] = mapped_column(Boolean, nullable=True)
    inference_latency_ms: Mapped[float | None] = mapped_column(Float, nullable=True)
    dataset_version: Mapped[str] = mapped_column(String(40), nullable=False, default="legacy")


class PredictionExplanation(Base):
    __tablename__ = "prediction_explanations"

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    prediction_id: Mapped[int] = mapped_column(ForeignKey("predictions.id"), unique=True)
    method: Mapped[str] = mapped_column(String(40))
    contributions: Mapped[list] = mapped_column(JSON)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utc_now)


class NudgeScenario(Base):
    __tablename__ = "nudge_scenarios"

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utc_now)
    threshold: Mapped[float] = mapped_column(Float)
    recovery_rate: Mapped[float] = mapped_column(Float)
    estimated_profit: Mapped[float] = mapped_column(Float)


class ThresholdExperiment(Base):
    __tablename__ = "threshold_experiments"

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    model_name: Mapped[str] = mapped_column(String(40))
    threshold: Mapped[float] = mapped_column(Float)
    recovery_rate: Mapped[float] = mapped_column(Float)
    estimated_profit: Mapped[float] = mapped_column(Float)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utc_now)


class NudgeExperiment(Base):
    __tablename__ = "nudge_experiments"

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    control_sessions: Mapped[int] = mapped_column(Integer)
    control_purchases: Mapped[int] = mapped_column(Integer)
    treatment_sessions: Mapped[int] = mapped_column(Integer)
    treatment_purchases: Mapped[int] = mapped_column(Integer)
    incremental_profit: Mapped[float] = mapped_column(Float)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utc_now)


class AuditLog(Base):
    __tablename__ = "audit_logs"

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    action: Mapped[str] = mapped_column(String(80), index=True)
    details: Mapped[dict] = mapped_column(JSON)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utc_now)


class UploadedDataset(Base):
    __tablename__ = "uploaded_datasets"

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    dataset_id: Mapped[str] = mapped_column(String(64), unique=True, index=True)
    name: Mapped[str] = mapped_column(String(200))
    original_filename: Mapped[str] = mapped_column(String(260))
    file_format: Mapped[str] = mapped_column(String(16))
    file_size_bytes: Mapped[int] = mapped_column(Integer)
    storage_path: Mapped[str] = mapped_column(String(600))
    artifact_dir: Mapped[str] = mapped_column(String(600))
    sha256: Mapped[str] = mapped_column(String(64))
    row_count: Mapped[int] = mapped_column(Integer)
    column_count: Mapped[int] = mapped_column(Integer)
    sheet_name: Mapped[str | None] = mapped_column(String(120), nullable=True)
    active_task: Mapped[str | None] = mapped_column(String(40), nullable=True)
    target_column: Mapped[str | None] = mapped_column(String(200), nullable=True)
    datetime_column: Mapped[str | None] = mapped_column(String(200), nullable=True)
    excluded_columns: Mapped[list] = mapped_column(JSON, default=list)
    active_run_id: Mapped[str | None] = mapped_column(String(64), nullable=True)
    config_json: Mapped[dict] = mapped_column(JSON, default=dict)
    profile_json: Mapped[dict] = mapped_column(JSON, default=dict)
    task_detection_json: Mapped[dict] = mapped_column(JSON, default=dict)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utc_now)
    updated_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utc_now, onupdate=utc_now)


class UniversalTrainingRun(Base):
    __tablename__ = "universal_training_runs"

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    dataset_id: Mapped[str] = mapped_column(String(64), index=True)
    run_id: Mapped[str] = mapped_column(String(64), unique=True, index=True)
    dataset_sha256: Mapped[str | None] = mapped_column(String(64), nullable=True)
    task_type: Mapped[str] = mapped_column(String(40))
    target_column: Mapped[str | None] = mapped_column(String(200), nullable=True)
    datetime_column: Mapped[str | None] = mapped_column(String(200), nullable=True)
    selected_model: Mapped[str | None] = mapped_column(String(80), nullable=True)
    status: Mapped[str] = mapped_column(String(24), default="completed")
    progress_json: Mapped[dict] = mapped_column(JSON, default=dict)
    error_message: Mapped[str | None] = mapped_column(String(1000), nullable=True)
    split_summary: Mapped[dict] = mapped_column(JSON, default=dict)
    results: Mapped[dict] = mapped_column(JSON, default=dict)
    feature_schema: Mapped[list] = mapped_column(JSON, default=list)
    manifest_path: Mapped[str] = mapped_column(String(600))
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utc_now)


class UniversalPrediction(Base):
    __tablename__ = "universal_predictions"

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    dataset_id: Mapped[str] = mapped_column(String(64), index=True)
    run_id: Mapped[str] = mapped_column(String(64))
    model_name: Mapped[str] = mapped_column(String(80))
    task_type: Mapped[str] = mapped_column(String(40))
    input_features: Mapped[dict] = mapped_column(JSON)
    prediction_output: Mapped[dict] = mapped_column(JSON)
    inference_latency_ms: Mapped[float] = mapped_column(Float)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utc_now)

