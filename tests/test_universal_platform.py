import io
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "backend"))

from app.db import Base, get_db
from app.main import app
from app.services.universal import storage


@pytest.fixture
def isolated_env(tmp_path, monkeypatch):
    upload_dir = tmp_path / "uploads"
    artifact_dir = tmp_path / "dataset_artifacts"
    upload_dir.mkdir()
    artifact_dir.mkdir()
    monkeypatch.setattr(storage, "UPLOAD_DIR", upload_dir)
    monkeypatch.setattr(storage, "DATASET_ARTIFACT_DIR", artifact_dir)

    engine = create_engine(f"sqlite:///{tmp_path / 'universal_test.db'}", connect_args={"check_same_thread": False})
    Base.metadata.create_all(engine)
    TestingSessionLocal = sessionmaker(bind=engine, autoflush=False, autocommit=False)

    def override_get_db():
        db = TestingSessionLocal()
        try:
            yield db
        finally:
            db.close()

    app.dependency_overrides[get_db] = override_get_db
    client = TestClient(app)
    yield client, upload_dir, artifact_dir
    app.dependency_overrides.clear()
    engine.dispose()


def _csv_bytes(df: pd.DataFrame) -> bytes:
    return df.to_csv(index=False).encode("utf-8")


def _xlsx_bytes(df: pd.DataFrame) -> bytes:
    buf = io.BytesIO()
    with pd.ExcelWriter(buf, engine="openpyxl") as writer:
        df.to_excel(writer, index=False, sheet_name="Data")
    return buf.getvalue()


def test_classification_csv_and_isolation_lifecycle(isolated_env):
    client, upload_dir, artifact_dir = isolated_env
    rng = np.random.default_rng(10)
    n = 120
    tenure = rng.integers(1, 60, size=n)
    monthly = rng.uniform(20, 120, size=n).round(2)
    contract = rng.choice(["Month-to-month", "One year", "Two year"], size=n)
    churn = ((tenure < 18) & (monthly > 65) | (contract == "Month-to-month") & (rng.random(n) > 0.45)).astype(int)
    df = pd.DataFrame({
        "customer_id": [f"C-{i:04d}" for i in range(n)],
        "tenure_months": tenure,
        "monthly_charges": monthly,
        "contract_type": contract,
        "support_tickets": rng.integers(0, 6, size=n),
        "churn": churn,
    })

    # Reject unsafe extension
    bad = client.post("/api/datasets/upload", files={"file": ("malware.exe", b"hello", "application/octet-stream")})
    assert bad.status_code == 422

    # Upload CSV
    res = client.post("/api/datasets/upload", files={"file": ("customer_churn.csv", _csv_bytes(df), "text/csv")})
    assert res.status_code == 200
    payload = res.json()
    ds_id = payload["dataset"]["dataset_id"]
    assert payload["profile"]["row_count"] == n
    assert "customer_id" in payload["profile"]["identifier_candidates"]
    assert payload["task_detection"]["suggested_task"] == "classification"
    assert payload["task_detection"]["suggested_target"] == "churn"

    # Train classification subset of recommended algorithms
    train_res = client.post(f"/api/datasets/{ds_id}/train", json={
        "task_type": "classification",
        "target_column": "churn",
        "algorithms": ["logistic_regression", "random_forest", "xgboost"],
        "tuning_trials": 1,
    })
    assert train_res.status_code == 200
    run = train_res.json()["run"]
    assert run["task_type"] == "classification"
    assert len(run["results"]["models"]) == 3
    for model in run["results"]["models"]:
        assert {"accuracy", "precision", "recall", "f1_score", "confusion_matrix"} <= set(model["metrics"])

    # Dynamic dashboard reflects customer churn dataset, not CartSense cart fields
    dash = client.get(f"/api/datasets/{ds_id}/dashboard").json()
    assert dash["trained"] is True
    assert dash["task_type"] == "classification"
    assert dash["domain"]["domain"] == "customer_churn"
    assert "cart_abandoned" not in str(dash["kpis"]).lower()

    # Dynamic prediction uses exact schema
    pred = client.post(f"/api/datasets/{ds_id}/predict", json={
        "features": {"tenure_months": 3, "monthly_charges": 98.5, "contract_type": "Month-to-month", "support_tickets": 4},
    })
    assert pred.status_code == 200
    p_data = pred.json()
    assert p_data["task_type"] == "classification"
    assert p_data["predicted_class"] in {"0", "1"}
    assert 0.0 <= p_data["confidence"] <= 1.0

    # Delete dataset and verify cleanup
    del_res = client.delete(f"/api/datasets/{ds_id}")
    assert del_res.status_code == 200
    assert not (upload_dir / ds_id).exists()
    assert not (artifact_dir / ds_id).exists()


def test_regression_excel_upload_and_prediction(isolated_env):
    client, _, _ = isolated_env
    rng = np.random.default_rng(20)
    n = 110
    sqft = rng.uniform(700, 3500, size=n).round(1)
    bedrooms = rng.integers(1, 6, size=n)
    city = rng.choice(["Austin", "Seattle", "Denver"], size=n)
    price = (sqft * 195 + bedrooms * 18000 + np.where(city == "Seattle", 65000, 0) + rng.normal(0, 12000, n)).round(2)
    df = pd.DataFrame({"sqft": sqft, "bedrooms": bedrooms, "city": city, "house_price": price})

    res = client.post("/api/datasets/upload", files={
        "file": ("housing_prices.xlsx", _xlsx_bytes(df), "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet"),
    })
    assert res.status_code == 200
    data = res.json()
    ds_id = data["dataset"]["dataset_id"]
    assert data["dataset"]["file_format"] == "xlsx"
    assert data["task_detection"]["suggested_task"] == "regression"
    assert data["task_detection"]["suggested_target"] == "house_price"

    train_res = client.post(f"/api/datasets/{ds_id}/train", json={
        "task_type": "regression",
        "target_column": "house_price",
        "algorithms": ["linear_regression", "random_forest_regressor", "xgboost_regressor"],
        "tuning_trials": 1,
    })
    assert train_res.status_code == 200
    models = train_res.json()["run"]["results"]["models"]
    assert len(models) == 3
    for m in models:
        assert {"mae", "mse", "rmse", "r2"} <= set(m["metrics"])
        assert m["metrics"]["r2"] > 0.5

    pred = client.post(f"/api/datasets/{ds_id}/predict", json={
        "features": {"sqft": 2000, "bedrooms": 3, "city": "Seattle"},
    })
    assert pred.status_code == 200
    out = pred.json()
    assert out["task_type"] == "regression"
    assert out["interval_low"] < out["predicted_value"] < out["interval_high"]


def test_clustering_dataset_and_pca_dashboard(isolated_env):
    client, _, _ = isolated_env
    rng = np.random.default_rng(30)
    c1 = rng.normal([10, 10], 1.2, size=(35, 2))
    c2 = rng.normal([45, 50], 1.5, size=(35, 2))
    c3 = rng.normal([80, 15], 1.3, size=(35, 2))
    pts = np.vstack([c1, c2, c3])
    df = pd.DataFrame({
        "annual_spend": pts[:, 0].round(2),
        "visit_frequency": pts[:, 1].round(2),
        "avg_basket": (pts[:, 0] * 1.4 + rng.normal(0, 2, len(pts))).round(2),
    })

    res = client.post("/api/datasets/upload", files={"file": ("segments.csv", _csv_bytes(df), "text/csv")})
    assert res.status_code == 200
    ds_id = res.json()["dataset"]["dataset_id"]

    train_res = client.post(f"/api/datasets/{ds_id}/train", json={
        "task_type": "clustering",
        "algorithms": ["kmeans", "agglomerative", "dbscan"],
    })
    assert train_res.status_code == 200
    run = train_res.json()["run"]
    assert run["task_type"] == "clustering"
    kmeans_res = next(m for m in run["results"]["models"] if m["name"] == "kmeans")
    assert kmeans_res["metrics"]["silhouette_score"] > 0.5
    assert kmeans_res["metrics"]["n_clusters"] >= 2

    dash = client.get(f"/api/datasets/{ds_id}/dashboard").json()
    chart_ids = {c["id"] for c in dash["charts"]}
    assert "cluster_pca" in chart_ids

    pred = client.post(f"/api/datasets/{ds_id}/predict", json={
        "features": {"annual_spend": 10.2, "visit_frequency": 9.8, "avg_basket": 14.0},
    })
    assert pred.status_code == 200
    assert pred.json()["task_type"] == "clustering"
    assert isinstance(pred.json()["cluster_id"], int)


def test_timeseries_forecasting_dataset(isolated_env):
    client, _, _ = isolated_env
    dates = pd.date_range("2025-01-01", periods=60, freq="D")
    rng = np.random.default_rng(40)
    sales = (1000 + np.arange(60) * 12 + np.sin(np.arange(60) / 3.0) * 35 + rng.normal(0, 8, 60)).round(2)
    df = pd.DataFrame({"order_date": dates.strftime("%Y-%m-%d"), "daily_sales": sales})

    res = client.post("/api/datasets/upload", files={"file": ("daily_sales.csv", _csv_bytes(df), "text/csv")})
    assert res.status_code == 200
    data = res.json()
    ds_id = data["dataset"]["dataset_id"]
    assert data["task_detection"]["suggested_task"] == "time_series"
    assert data["task_detection"]["suggested_datetime"] == "order_date"

    train_res = client.post(f"/api/datasets/{ds_id}/train", json={
        "task_type": "time_series",
        "target_column": "daily_sales",
        "datetime_column": "order_date",
        "algorithms": ["arima", "exponential_smoothing", "lag_ridge"],
        "forecast_horizon": 7,
    })
    assert train_res.status_code == 200
    run = train_res.json()["run"]
    assert run["task_type"] == "time_series"
    assert len(run["results"]["models"]) == 3
    for m in run["results"]["models"]:
        assert {"mae", "rmse", "mape", "future_forecast"} <= set(m["metrics"])
        assert len(m["metrics"]["future_forecast"]) == 7

    pred = client.post(f"/api/datasets/{ds_id}/predict", json={"features": {"horizon": 5}})
    assert pred.status_code == 200
    assert len(pred.json()["forecast"]) == 5


def test_anomaly_detection_dataset(isolated_env):
    client, _, _ = isolated_env
    rng = np.random.default_rng(50)
    normal = rng.normal(50, 5, size=(92, 3))
    anomalies = rng.uniform(140, 220, size=(8, 3))
    x = np.vstack([normal, anomalies])
    labels = np.array([0] * 92 + [1] * 8)
    df = pd.DataFrame({
        "tx_amount": x[:, 0].round(2),
        "velocity": x[:, 1].round(2),
        "device_risk": x[:, 2].round(2),
        "is_fraud": labels,
    })

    res = client.post("/api/datasets/upload", files={"file": ("fraud_tx.csv", _csv_bytes(df), "text/csv")})
    assert res.status_code == 200
    ds_id = res.json()["dataset"]["dataset_id"]

    train_res = client.post(f"/api/datasets/{ds_id}/train", json={
        "task_type": "anomaly_detection",
        "algorithms": ["isolation_forest", "local_outlier_factor"],
        "anomaly_label_column": "is_fraud",
    })
    assert train_res.status_code == 200
    run = train_res.json()["run"]
    iso = next(m for m in run["results"]["models"] if m["name"] == "isolation_forest")
    assert iso["metrics"]["precision"] >= 0.5
    assert iso["metrics"]["recall"] >= 0.5

    pred = client.post(f"/api/datasets/{ds_id}/predict", json={
        "features": {"tx_amount": 200.0, "velocity": 195.0, "device_risk": 210.0},
    })
    assert pred.status_code == 200
    assert pred.json()["is_anomaly"] is True


def test_one_click_automl_lifecycle_patch_runs_explain_and_cancel(isolated_env):
    import time

    client, _, _ = isolated_env
    rng = np.random.default_rng(77)
    n = 100
    f1 = rng.uniform(10, 100, size=n).round(2)
    f2 = rng.uniform(1, 20, size=n).round(2)
    cat = rng.choice(["North", "South", "West"], size=n)
    target = (f1 * 3.2 + f2 * 12.0 + np.where(cat == "North", 45.0, 0.0) + rng.normal(0, 6.0, n)).round(2)
    df = pd.DataFrame({
        "region": cat,
        "feature_alpha": f1,
        "feature_beta": f2,
        "constant_col": "same_val",
        "revenue_target": target,
    })

    up = client.post("/api/datasets/upload", files={"file": ("regional_rev.csv", _csv_bytes(df), "text/csv")})
    assert up.status_code == 200
    payload = up.json()
    ds_id = payload["dataset"]["dataset_id"]
    assert "constant_col" in payload["profile"]["constant_columns"]

    # Patch dataset name
    patch = client.patch(f"/api/datasets/{ds_id}", json={"name": "Regional Revenue Clean"})
    assert patch.status_code == 200
    assert patch.json()["dataset"]["name"] == "Regional Revenue Clean"

    # Trigger One-Click AutoML
    start = client.post(f"/api/datasets/{ds_id}/analyze-train", json={"tuning_trials": 1})
    assert start.status_code == 202
    run_id = start.json()["run_id"]

    # Poll until completed (max 30s)
    job = None
    for _ in range(60):
        status_res = client.get(f"/api/datasets/{ds_id}/jobs/{run_id}")
        assert status_res.status_code == 200
        job = status_res.json()
        if job["status"] in {"completed", "failed", "cancelled"}:
            break
        time.sleep(0.25)

    assert job is not None
    assert job["status"] == "completed", f"Unexpected job status: {job}"

    # Verify Training History, Explainability, Residual Analysis, and Score Explanation
    runs_res = client.get(f"/api/datasets/{ds_id}/runs")
    assert runs_res.status_code == 200
    runs_data = runs_res.json()
    assert runs_data["active_run_id"] == run_id
    assert len(runs_data["runs"]) == 1
    assert runs_data["runs"][0]["is_active"] is True

    explain_res = client.get(f"/api/datasets/{ds_id}/explain")
    assert explain_res.status_code == 200
    exp = explain_res.json()
    assert exp["run_id"] == run_id
    assert exp["score_explanation"]["available"] is True
    assert exp["score_explanation"]["generalization_gap"] is not None
    assert exp["residual_analysis"] is not None
    assert len(exp["residual_analysis"]["sample_points"]) > 0
    assert len(exp["explainability"]["global_shap"]) > 0

    # Local SHAP in prediction response
    pred_res = client.post(f"/api/datasets/{ds_id}/predict", json={
        "features": {"region": "North", "feature_alpha": 65.0, "feature_beta": 12.0},
    })
    assert pred_res.status_code == 200
    assert "local_explanation" in pred_res.json()

    # Start second run and immediately cancel it; verify original active_run_id stays intact!
    start2 = client.post(f"/api/datasets/{ds_id}/analyze-train", json={"tuning_trials": 2})
    if start2.status_code == 202:
        run2 = start2.json()["run_id"]
        cancel_res = client.post(f"/api/datasets/{ds_id}/jobs/{run2}/cancel")
        assert cancel_res.status_code == 200
        for _ in range(30):
            s2 = client.get(f"/api/datasets/{ds_id}/jobs/{run2}").json()
            if s2["status"] in {"cancelled", "completed", "failed"}:
                break
            time.sleep(0.15)
        detail_after = client.get(f"/api/datasets/{ds_id}").json()
        assert detail_after["dataset"]["active_run_id"] == run_id
        assert detail_after["latest_run"]["run_id"] == run_id
