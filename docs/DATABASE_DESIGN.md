# Database Design

## 1. Engine & Migration Strategy (`backend/app/db.py`)

- **Local Development:** SQLite (`sqlite:///<backend>/cartsense.db`) with `check_same_thread=False`.
- **Container / Production:** PostgreSQL 16 via `postgresql+psycopg://...` and `pool_pre_ping=True`.
- **Idempotent Startup Migration (`migrate_schema()`):**
  1. Calls `Base.metadata.create_all(bind=engine)` during FastAPI `lifespan` startup.
  2. Inspects the `predictions` table and dynamically issues `ALTER TABLE predictions ADD COLUMN ...` for any missing synthetic-cart columns (`abandonment_probability`, `predicted_cart_abandoned`, `inference_latency_ms`, `dataset_version DEFAULT 'legacy'`), preserving historical UCI purchase-intention rows while isolating them from `DATASET_VERSION = "synthetic-cart-v1"` queries.

## 2. Entity-Relationship Overview

```mermaid
erDiagram
    training_runs ||--o{ model_metrics : "records metrics for"
    predictions ||--o| prediction_explanations : "explained by"

    training_runs {
        int id PK
        string status
        datetime started_at
        datetime completed_at
        int dataset_rows
        string split_strategy
    }

    model_versions {
        int id PK
        string name UK
        string artifact_path
        datetime created_at
    }

    model_metrics {
        int id PK
        string model_name
        int training_run_id FK
        json metrics
    }

    predictions {
        int id PK
        string model_name
        datetime created_at
        float purchase_probability
        float no_purchase_risk
        bool predicted_purchase
        json input_features
        float abandonment_probability
        bool predicted_cart_abandoned
        float inference_latency_ms
        string dataset_version
    }

    prediction_explanations {
        int id PK
        int prediction_id FK
        string method
        json contributions
        datetime created_at
    }

    nudge_scenarios {
        int id PK
        datetime created_at
        float threshold
        float recovery_rate
        float estimated_profit
    }

    threshold_experiments {
        int id PK
        string model_name
        float threshold
        float recovery_rate
        float estimated_profit
        datetime created_at
    }

    nudge_experiments {
        int id PK
        int control_sessions
        int control_purchases
        int treatment_sessions
        int treatment_purchases
        float incremental_profit
        datetime created_at
    }

    audit_logs {
        int id PK
        string action
        json details
        datetime created_at
    }

    users {
        int id PK
        string email UK
        datetime created_at
    }

    shopping_sessions {
        int id PK
        datetime created_at
        json features
        bool recorded_purchase
        bool cart_abandoned
    }
```

## 3. Table Catalog (`backend/app/models/records.py`)

| Table Name | ORM Class | Primary Purpose | Actively Written By |
|---|---|---|---|
| `training_runs` | `TrainingRun` | Tracks training lifecycle (`running`, `completed`, `failed`), row count, and split strategy | `POST /api/models/train` |
| `model_versions` | `ModelVersion` | Upserts active artifact file paths per model (`adaboost`, `xgboost`, `catboost`) | `POST /api/models/train` |
| `model_metrics` | `ModelMetric` | Stores held-out test & calibration metrics JSON per `training_run_id` | `POST /api/models/train` |
| `predictions` | `Prediction` | Persists 23 sanitized `input_features` (no `session_id`, `customer_id`, or `pincode`), calibrated `abandonment_probability`, latency, and `dataset_version` | `POST /api/predict` |
| `prediction_explanations` | `PredictionExplanation` | Caches local TreeSHAP contributions keyed by `prediction_id` | `GET /explain/{prediction_id}` |
| `nudge_scenarios` | `NudgeScenario` | Logs evaluated threshold, assumed recovery rate, and scenario profit | `POST /api/nudge/optimize` |
| `threshold_experiments` | `ThresholdExperiment` | Records model-specific threshold scenario sweeps | `POST /api/nudge/optimize` |
| `nudge_experiments` | `NudgeExperiment` | Stores randomized A/B test control/treatment counts and incremental profit | `POST /experiments/nudges/evaluate` |
| `audit_logs` | `AuditLog` | Append-only audit events (`synthetic_model_training`, `synthetic_cart_prediction`, `randomized_nudge_experiment`) | `routes.py` |
| `users` | `User` | Reserved schema for future user management (0 rows; no auth routes currently wired) | — |
| `shopping_sessions` | `ShoppingSession` | Reserved schema for persisting raw session records (0 rows; CSV used directly) | — |

## 4. Privacy & Data Isolation Rules

- **No PII or Identifiers Stored in Predictions:** `SessionFeatures` forbids extra fields (`extra="forbid"`), so `session_id`, `customer_id`, and `pincode` are never accepted or persisted in `predictions.input_features`.
- **Legacy Row Isolation:** Queries in `dashboard_summary`, `recent_predictions`, `metrics`, `explain_prediction`, and `get_monitoring_status` filter strictly by `dataset_version == "synthetic-cart-v1"`.
