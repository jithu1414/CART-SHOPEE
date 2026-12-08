# API Documentation

Interactive OpenAPI documentation is served automatically by FastAPI at `GET /docs` and `GET /openapi.json`.

Base URL (local development): `http://localhost:8000`

All endpoints add an `X-Process-Time-Ms` response header via HTTP middleware (`backend/app/main.py`).

---

## 1. Core Endpoints

### `GET /api/health` (alias: `GET /health`)
Checks dataset availability and whether matching trained artifacts exist.

**Response (`200 OK`):**
```json
{
  "status": "ok",
  "dataset_available": true,
  "dataset_type": "synthetic",
  "target": "cart_abandoned",
  "models_trained": true,
  "dataset_path": "C:\\Users\\ASUS\\e commerce\\backend\\data\\cartsense_synthetic_cart_sessions_100k.csv"
}
```
If the CSV is missing, `status` is `"dataset_missing"` and `dataset_available` is `false`.

---

### `GET /api/dashboard/summary` (alias: `GET /analytics/overview`)
Returns dataset overview metrics combined with persisted prediction counts, high-risk counts, latest nudge scenario profit, active model test metrics, and configured risk cutoffs. Returns `503` if the CSV is missing.

**Response (`200 OK`, abbreviated):**
```json
{
  "dataset_name": "cartsense_synthetic_cart_sessions_100k.csv",
  "dataset_type": "synthetic",
  "total_sessions": 100000,
  "abandoned_sessions": 63550,
  "completed_purchases": 36450,
  "abandonment_rate": 0.6355,
  "purchase_completion_rate": 0.3645,
  "average_cart_value_inr": 2731.5072717,
  "high_risk_sessions": 12,
  "potential_nudge_opportunities": 12,
  "estimated_profit_inr": 0.0,
  "model_trained": true,
  "model_metrics": { "accuracy": 0.5369333333333334, "pr_auc": 0.6748279411077964 },
  "prediction_count": 30,
  "risk_cutoffs": { "low_below": 0.35, "high_at_or_above": 0.65 }
}
```

---

### `GET /api/dataset/overview`
Returns dataset-only summary metrics (`total_sessions`, `abandoned_sessions`, `completed_purchases`, `abandonment_rate`, `duplicate_rows`, `missing_cells`, `invalid_timestamps`, `timestamp_start`, `timestamp_end`, `column_count`, `target_label`, `dataset_note`). Returns `503` if CSV is missing or `422` on schema validation error.

---

### `GET /api/dataset/columns`
Lists all 30 columns with `dtype`, `missing`, `unique`, `used_for_training` (`true` for the 23 features), and `excluded_reason` for the 7 excluded columns, plus `feature_count: 23` and `excluded_columns`.

---

### `GET /api/eda/summary`
Returns `overview()` merged with `shape`, `dtypes`, `class_distribution`, `duplicate_session_ids`, `duplicate_customer_ids`, `categorical_cardinality`, `numeric_summary` (`describe()` stats for the 11 numeric features), `chronological_split_available`, and `customer_repetition_note`.

---

### `GET /api/eda/charts`
Returns chart-ready series for:
- `target_distribution`
- `abandonment_by_device`, `abandonment_by_product_category`, `abandonment_by_visitor_type`, `abandonment_by_traffic_source`, `abandonment_by_month`, `abandonment_by_payment_method`
- `weekend_analysis`
- `session_activity` (`single_page_sessions`, `single_page_rate`, `average_session_duration_sec`, `average_pages_viewed`)
- `cart_value_distribution` (12-bin histogram)
- `synthetic_nudge_response_distribution` & `nudge_response_note`

---

### `GET /api/simulator/defaults`
Returns dataset medians (numeric) and modes (categorical) for all 23 `SessionFeatures` so the 5-input simulator can populate the remaining 18 context features deterministically.

**Response (`200 OK`):**
```json
{
  "features": {
    "items_in_cart": 3,
    "cart_value_inr": 2315.045,
    "discount_percent": 12.1,
    "pages_viewed": 6,
    "product_views": 9,
    "session_duration_sec": 281.0,
    "time_to_checkout_sec": 457.0,
    "previous_purchases": 2,
    "days_since_last_visit": 19.0,
    "delivery_fee_inr": 0.0,
    "hour_of_day": 11,
    "state": "Tamil Nadu",
    "city": "Delhi",
    "product_category": "Grocery",
    "device_type": "Tablet",
    "traffic_source": "Paid Search",
    "visitor_type": "Returning_Visitor",
    "coupon_used": false,
    "payment_method_selected": "UPI",
    "stock_available": true,
    "day_of_week": "Friday",
    "month": "Aug",
    "is_weekend": false
  }
}
```

---

### `GET /api/models` and `GET /api/models/compare` (alias: `GET /models`)
Returns model readiness (`trained`, `dataset_available`, `dataset_is_synthetic`), `selected_model`, test `models` metrics list, `split`, `trained_at`, `best_parameters`, and `optimization_history`. Note: `/api/models/compare` maps to the same handler as `/api/models`.

---

### `POST /api/models/train` (alias: `POST /models/train`)
Runs Optuna tuning, calibration, threshold selection, and held-out evaluation for `adaboost`, `xgboost`, and `catboost`, saves `.joblib` artifacts + `manifest.json`, and persists `TrainingRun`, `ModelMetric`, `ModelVersion`, and `AuditLog` rows.

**Request Body (`TrainingRequest`):**
```json
{
  "tuning_trials": 3
}
```
(`tuning_trials` integer `1..20`, default `3`).

**Response (`200 OK`):** Same schema as `GET /api/models` (`ModelsResponse`). Returns `503` if CSV missing, `422` on validation/dependency errors.

---

### `POST /api/predict` (alias: `POST /predict`)
Predicts calibrated `cart_abandoned` probability for a single session, classifies risk (`low` < `0.35`, `medium` `0.35..<0.65`, `high` >= `0.65`), compares against the model's operating threshold, persists a `Prediction` + `AuditLog` row, and returns the result.

**Request Body (`PredictionRequest`):**
`SessionFeatures` enforces `extra="forbid"` — passing `session_id`, `customer_id`, `pincode`, `cart_abandoned`, or `synthetic_nudge_response` returns HTTP `422`.
```json
{
  "model": "xgboost",
  "features": {
    "state": "Maharashtra",
    "city": "Mumbai",
    "product_category": "Electronics",
    "device_type": "Mobile",
    "traffic_source": "Paid Search",
    "visitor_type": "New_Visitor",
    "items_in_cart": 4,
    "cart_value_inr": 3499.0,
    "discount_percent": 10.0,
    "coupon_used": false,
    "pages_viewed": 7,
    "product_views": 11,
    "session_duration_sec": 420.0,
    "time_to_checkout_sec": 600.0,
    "previous_purchases": 0,
    "days_since_last_visit": 14.0,
    "payment_method_selected": "UPI",
    "delivery_fee_inr": 0.0,
    "stock_available": true,
    "hour_of_day": 20,
    "day_of_week": "Saturday",
    "month": "Nov",
    "is_weekend": true
  }
}
```
(`model` is optional; defaults to `selected_model` from `manifest.json`).

**Response (`200 OK`, `PredictionResponse`):**
```json
{
  "prediction_id": 31,
  "model": "xgboost",
  "abandonment_probability": 0.6842,
  "risk_category": "high",
  "predicted_cart_abandoned": true,
  "decision_threshold": 0.6488991379737854,
  "recommended_next_action": "Consider nudge eligibility; response is unproven and should be tested.",
  "inference_latency_ms": 4.21,
  "synthetic_data_warning": "Prediction is based on synthetic data and is not evidence of real customer behavior."
}
```

---

### `POST /api/nudge/optimize` (alias: `POST /optimization/profit`)
Sweeps validation thresholds `0.00` to `1.00` (101 steps) using `{model}_validation.joblib` and computes scenario profit: `TP * (recovered_order_margin * recovery_rate - nudge_cost) - FP * nudge_cost`. Persists `NudgeScenario` and `ThresholdExperiment` rows.

**Request Body (`NudgeOptimizationRequest`):**
```json
{
  "model": "xgboost",
  "threshold": 0.65,
  "recovery_rate": 0.5,
  "nudge_cost": 30,
  "recovered_order_margin": 80
}
```
(`model` and `threshold` are optional; omitting `threshold` selects the profit-maximizing threshold).

**Response (`200 OK`, `NudgeOptimizationResponse`):**
```json
{
  "threshold": 1.0,
  "true_positives": 0,
  "false_positives": 0,
  "estimated_profit": -0.0,
  "validation_sessions": 5000,
  "model": "xgboost",
  "recovery_rate": 0.1,
  "nudge_cost_inr": 30.0,
  "recovered_order_margin_inr": 80.0,
  "recommended_threshold": 1.0,
  "scenario_estimate": true,
  "evaluation_split": "chronological validation threshold-selection subset",
  "formula": "TP × (₹80 × 0.100 − ₹30) − FP × ₹30",
  "actual_recovered_purchases": null,
  "realized_profit": null,
  "warning": "Abandonment risk does not show that an individual responds to a nudge. Recovery rate is an assumption.",
  "rows": [
    { "threshold": 0.0, "true_positives": 3180, "false_positives": 1820, "estimated_profit": -124560.0, "validation_sessions": 5000 }
  ]
}
```
*(Example above reflects `recovery_rate=0.1, nudge_cost=30, recovered_order_margin=80` where marginal TP profit `80*0.1 - 30 = -22` is negative, so `recommended_threshold = 1.0`).*

---

### `GET /api/shap/global`
Query parameter: `?model=xgboost` (optional; defaults to `selected_model`).
- For `xgboost` and `catboost`: samples up to 400 rows (`random_state=42`) and returns top-20 `mean_absolute_shap` features (`method: "TreeSHAP"`, `available: true`).
- For `adaboost`: returns `available: false`, `method: "weighted absolute LogisticRegression coefficients (not SHAP)"`, and normalized `features` importances.

**Response (`200 OK`, XGBoost excerpt):**
```json
{
  "model": "xgboost",
  "method": "TreeSHAP",
  "available": true,
  "sample_size": 400,
  "target": "cart_abandoned",
  "dataset_type": "synthetic",
  "warning": "SHAP describes model associations and does not establish causation.",
  "features": [
    { "feature": "discount_percent", "mean_absolute_shap": 0.06225074455142021 },
    { "feature": "session_duration_sec", "mean_absolute_shap": 0.05254531279206276 }
  ]
}
```

---

### `POST /api/shap/explain`
Computes local top-10 TreeSHAP feature contributions for a single `SessionFeatures` payload (`xgboost` or `catboost`). Returns HTTP `422` if `model == "adaboost"`.

**Request Body (`ExplainRequest`):** Same structure as `PredictionRequest` (`{ "model": "xgboost", "features": { ... } }`).

**Response (`200 OK`):**
```json
{
  "model": "xgboost",
  "available": true,
  "method": "TreeSHAP",
  "message": "Positive contributions push the score toward cart abandonment; negative contributions push it toward purchase completion. Contributions are model-score units, not causal effects.",
  "contributions": [
    { "feature": "device_type_mobile", "contribution": -0.035844046622514725 },
    { "feature": "discount_percent", "contribution": -0.032121483236551285 }
  ]
}
```

---

### `GET /api/monitoring/status`
Returns active model health, dataset quality metrics, persisted `prediction_volume`, `average_inference_latency_ms`, `risk_distribution`, and exploratory PSI drift over up to `1,000` recent `synthetic-cart-v1` predictions (requires `>= 30` predictions for PSI).

**Response (`200 OK`, when `< 30` predictions or trained):**
```json
{
  "dataset_available": true,
  "trained": true,
  "dataset_is_synthetic": true,
  "current_model": "xgboost",
  "trained_at": "2026-12-07T09:06:47Z",
  "data_quality": { "missing_cells": 0, "duplicate_rows": 0, "invalid_timestamps": 0 },
  "drift": {
    "available": true,
    "sample_size": 30,
    "thresholds": { "watch": 0.1, "significant": 0.2 },
    "features": [ ... ]
  },
  "prediction_volume": 30,
  "recent_prediction_sample_size": 30,
  "average_inference_latency_ms": 18.4,
  "risk_distribution": { "low": 0, "medium": 18, "high": 12 },
  "monitoring_data_is_simulated": false
}
```

---

## 2. Additional & Compatibility Endpoints (`backend/app/api/routes.py`)

| Method & Path | Purpose |
|---|---|
| `GET /metrics` | Process uptime, total request count, error rate, average request latency, and DB counts |
| `GET /api/eda/report` (alias: `GET /analytics/report`) | Downloadable `cartsense-synthetic-eda.json` combining `eda_summary`, `eda_charts`, and `feature_analytics` |
| `GET /analytics/target-distribution` | Binary `cart_abandoned` value counts |
| `GET /analytics/features` | Per-feature histograms/rates, correlation matrix, and segment tables |
| `GET /analytics/recent-predictions` | Latest 10 `synthetic-cart-v1` predictions and risk distribution |
| `GET /optimization/thresholds` | Query-parameter version of nudge threshold sweep (`recovery_rate`, `nudge_cost`, `recovered_order_margin`, `model`) |
| `GET /explain/{prediction_id}` | Looks up a persisted `Prediction`, computes TreeSHAP, and saves `PredictionExplanation` |
| `POST /experiments/nudges/evaluate` | Two-sided z-test & incremental profit calculator for randomized A/B tests (`randomized_assignment: true` required) |
