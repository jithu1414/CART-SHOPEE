import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import pytest
from pydantic import ValidationError

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "backend"))

from app.schemas.api import SessionFeatures
from app.services import data, training


def _synthetic_fixture(rows=200):
    start = datetime(2025, 1, 1, tzinfo=timezone.utc)
    records = []
    for index in range(rows):
        target = index % 2
        records.append({
            "session_id": f"session-{index}",
            "customer_id": f"customer-{index}",
            "session_timestamp": (start + timedelta(days=index * 3)).isoformat(),
            "state": f"State-{index % 3}",
            "city": f"City-{index % 5}",
            "pincode": f"{100000 + index % 10}",
            "product_category": f"Category-{index % 4}",
            "device_type": f"Device-{index % 2}",
            "traffic_source": f"Source-{index % 3}",
            "visitor_type": f"Visitor-{index % 2}",
            "items_in_cart": index % 6,
            "cart_value_inr": float(100 + (index * 17) % 5000),
            "discount_percent": float(index % 40),
            "coupon_used": str(index % 2 == 0),
            "pages_viewed": index % 20,
            "product_views": index % 12,
            "session_duration_sec": float(index * 3),
            "time_to_checkout_sec": float(index * 2),
            "previous_purchases": index % 8,
            "days_since_last_visit": float(index % 50),
            "payment_method_selected": f"Payment-{index % 3}",
            "delivery_fee_inr": float(index % 250),
            "stock_available": str(index % 2 == 0),
            "hour_of_day": index % 24,
            "day_of_week": f"Day-{index % 7}",
            "month": f"Month-{index % 12}",
            "is_weekend": index % 7 in (5, 6),
            "purchase_completed": 1 - target,
            "synthetic_nudge_response": int(index % 5 == 0),
            "cart_abandoned": target,
        })
    return pd.DataFrame(records)


@pytest.fixture
def dataset_file(tmp_path, monkeypatch):
    path = tmp_path / "cartsense_synthetic_cart_sessions_100k.csv"
    _synthetic_fixture().to_csv(path, index=False)
    monkeypatch.setattr(data, "DATA_PATH", path)
    monkeypatch.setattr(training, "DATA_PATH", path)
    monkeypatch.setattr(training, "ARTIFACT_DIR", tmp_path / "artifacts")
    data.clear_dataset_cache()
    yield path
    data.clear_dataset_cache()


def test_dataset_schema_and_leakage_exclusions(dataset_file):
    frame = data.get_dataset()

    assert frame.shape == (200, 30)
    assert data.TARGET == "cart_abandoned"
    assert len(data.FEATURES) == 23
    assert not set(data.FEATURES) & {
        "session_id", "customer_id", "session_timestamp", "pincode",
        "purchase_completed", "synthetic_nudge_response", "cart_abandoned",
    }
    columns = data.dataset_columns()
    assert columns["feature_count"] == 23
    assert not next(item for item in columns["columns"] if item["name"] == "synthetic_nudge_response")["used_for_training"]


def test_eda_and_charts_are_computed_from_loaded_rows(dataset_file):
    charts = data.eda_charts()
    summary = data.overview()
    eda = data.eda_summary()

    assert summary["total_sessions"] == 200
    assert summary["abandoned_sessions"] == 100
    assert summary["dataset_type"] == "synthetic"
    assert sum(item["value"] for item in charts["target_distribution"]) == 200
    assert len(charts["abandonment_by_month"]) > 1
    assert eda["shape"] == {"rows": 200, "columns": 30}
    assert "not a measured marketing response" in charts["nudge_response_note"]


def test_dataset_validation_fails_explicitly_for_missing_required_column(tmp_path, monkeypatch):
    path = tmp_path / "invalid.csv"
    _synthetic_fixture().drop(columns=["cart_abandoned"]).to_csv(path, index=False)
    monkeypatch.setattr(data, "DATA_PATH", path)
    data.clear_dataset_cache()

    with pytest.raises(ValueError, match="cart_abandoned"):
        data.get_dataset()
    data.clear_dataset_cache()


def test_missing_dataset_disables_analytics_and_stale_models(dataset_file, tmp_path, monkeypatch):
    from fastapi import HTTPException

    from app.api import routes

    missing = tmp_path / "not-present.csv"
    monkeypatch.setattr(data, "DATA_PATH", missing)
    monkeypatch.setattr(training, "DATA_PATH", missing)
    data.clear_dataset_cache()

    assert routes.health()["dataset_available"] is False
    assert routes.get_models()["trained"] is False
    with pytest.raises(HTTPException) as error:
        routes.dataset_overview()
    assert error.value.status_code == 503


def test_database_schema_migration_adds_new_cart_prediction_fields(tmp_path, monkeypatch):
    from sqlalchemy import create_engine, inspect, text

    import app.db as db_module

    engine = create_engine(f"sqlite:///{tmp_path / 'legacy.db'}")
    with engine.begin() as connection:
        connection.execute(text("CREATE TABLE predictions (id INTEGER PRIMARY KEY)"))
    monkeypatch.setattr(db_module, "engine", engine)

    db_module.migrate_schema()

    columns = {column["name"] for column in inspect(engine).get_columns("predictions")}
    assert {"abandonment_probability", "predicted_cart_abandoned", "inference_latency_ms", "dataset_version"} <= columns
    engine.dispose()


def test_chronological_split_purges_customer_overlap(dataset_file):
    frame = data.get_dataset()
    frame["customer_id"] = [f"customer-{index // 2}" for index in range(len(frame))]
    frame.loc[140, "customer_id"] = frame.loc[138, "customer_id"]
    frame.loc[150, "customer_id"] = frame.loc[148, "customer_id"]

    partitions, report = training.chronological_splits(frame)
    customer_sets = [set(part["customer_id"]) for part in partitions.values()]

    assert partitions["train"]["session_timestamp"].max() < partitions["tuning_validation"]["session_timestamp"].min()
    assert report["customer_overlap_purged"] > 0
    for index, customers in enumerate(customer_sets):
        assert all(not customers.intersection(later) for later in customer_sets[index + 1:])


def test_prediction_schema_rejects_target_and_identifier_fields(dataset_file):
    features = data.get_dataset().iloc[0][data.FEATURES].to_dict()
    SessionFeatures(**features)

    with pytest.raises(ValidationError):
        SessionFeatures(**features, cart_abandoned=1)


def test_profit_sweep_uses_abandonment_positive_class(dataset_file, tmp_path, monkeypatch):
    monkeypatch.setattr(training, "ARTIFACT_DIR", tmp_path)
    joblib.dump(
        {"y": np.array([1, 0, 1]), "probabilities": np.array([0.8, 0.9, 0.4])},
        tmp_path / "xgboost_validation.joblib",
    )

    result = training.optimize_nudge("xgboost", 0.5, 30, 80, 0.5)

    assert result["true_positives"] == 1
    assert result["false_positives"] == 1
    assert result["estimated_profit"] == -20
    assert result["scenario_estimate"] is True
    assert result["actual_recovered_purchases"] is None


def test_all_models_train_with_validation_only_tuning_and_save(dataset_file):
    result = training.train_models(tuning_trials=1)

    assert {item["name"] for item in result["results"]} == {"adaboost", "xgboost", "catboost"}
    assert result["split"]["strategy"].startswith("chronological 70/15/15")
    assert "synthetic_nudge_response" in result["excluded_features"]
    assert all((training.ARTIFACT_DIR / f"{name}.joblib").is_file() for name in ("adaboost", "xgboost", "catboost"))
    assert training.available_models()["trained"] is True


def test_api_flow_uses_saved_models_and_synthetic_dataset(dataset_file, tmp_path):
    from sqlalchemy import create_engine
    from sqlalchemy.orm import sessionmaker

    from app.db import Base
    from app.api import routes
    from app.schemas.api import (
        ExplainRequest,
        HealthResponse,
        ModelsResponse,
        NudgeOptimizationRequest,
        NudgeOptimizationResponse,
        PredictionRequest,
        PredictionResponse,
    )

    training.train_models(tuning_trials=1)
    engine = create_engine(f"sqlite:///{tmp_path / 'api.db'}", connect_args={"check_same_thread": False})
    Base.metadata.create_all(engine)
    session = sessionmaker(bind=engine, autoflush=False, autocommit=False)()
    features = SessionFeatures(**data.get_dataset().iloc[0][data.FEATURES].to_dict())

    HealthResponse.model_validate(routes.health())
    assert routes.eda_charts()["target_distribution"]
    ModelsResponse.model_validate(routes.get_models())
    prediction = routes.predict(PredictionRequest(model="xgboost", features=features), session)
    PredictionResponse.model_validate(prediction)
    assert 0 <= prediction["abandonment_probability"] <= 1
    assert prediction["risk_category"] in {"low", "medium", "high"}

    local_explanation = routes.shap_explain(ExplainRequest(model="xgboost", features=features))
    assert local_explanation["available"] is True
    assert routes.shap_global("xgboost")["available"] is True
    optimization = routes.optimize_nudges(
        NudgeOptimizationRequest(model="xgboost", recovery_rate=0.3), session
    )
    NudgeOptimizationResponse.model_validate(optimization)
    assert optimization["scenario_estimate"] is True
    assert routes.get_monitoring_status(session)["trained"] is True
    assert routes.recent_predictions(session)["predictions"]
    assert routes.dashboard_summary(session)["dataset_type"] == "synthetic"
    session.close()
    engine.dispose()
