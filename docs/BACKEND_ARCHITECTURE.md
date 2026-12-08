# Backend Architecture

## 1. Overview

The backend is a Python 3.12 **FastAPI** application (`version="2.0.0"`) structured into clear configuration, database, ORM, schema, routing, and service layers under `backend/app/`. Supporting CLI scripts for dataset synthesis, model training, and EDA export live under `backend/training/`.

## 2. Package Layout

```text
backend/
├── Dockerfile
├── requirements.txt
├── start.ps1
├── app/
│   ├── main.py                  # FastAPI app, lifespan DB migration, CORS, latency middleware
│   ├── db.py                    # SQLAlchemy engine, SessionLocal, get_db(), migrate_schema()
│   ├── core/
│   │   └── config.py            # Environment-backed paths, risk cutoffs, CORS origins
│   ├── models/
│   │   ├── __init__.py
│   │   └── records.py           # 11 SQLAlchemy 2.0 ORM models
│   ├── schemas/
│   │   └── api.py               # Pydantic v2 request/response contracts
│   ├── api/
│   │   └── routes.py            # 24 route registrations (15 primary /api/* + compatibility/extra endpoints)
│   └── services/
│       ├── data.py              # Dataset loading, validation, caching, EDA, simulator defaults
│       ├── model_registry.py    # Allowed model names validation (adaboost, xgboost, catboost)
│       ├── training.py          # Chronological splitting, Optuna tuning, calibration, inference, PSI, nudges
│       └── explain.py           # TreeSHAP (XGBoost, CatBoost) & AdaBoost weighted coefficient importance
├── training/
│   ├── generate_synthetic_dataset.py  # Generates 100K deterministic synthetic CSV
│   ├── train.py                       # CLI wrapper calling train_models()
│   └── generate_eda.py                # CLI wrapper writing reports/eda_summary.json
├── artifacts/                   # Persisted .joblib bundles and manifest.json
├── data/                        # Dataset CSV directory
└── tests/                       # Unit tests for data normalization, splits, and importance
```

## 3. Configuration (`backend/app/core/config.py`)

| Environment Variable | Default Value | Purpose |
|---|---|---|
| `DATA_PATH` | `<backend>/data/cartsense_synthetic_cart_sessions_100k.csv` | Path to the 30-column synthetic dataset |
| `ARTIFACT_DIR` | `<backend>/artifacts` | Directory for `.joblib` model artifacts and `manifest.json` |
| `DATABASE_URL` | `sqlite:///<backend>/cartsense.db` | SQLAlchemy connection string (PostgreSQL in Docker Compose) |
| `ABANDONMENT_LOW_RISK` | `0.35` | Upper exclusive bound for `"low"` risk category |
| `ABANDONMENT_HIGH_RISK` | `0.65` | Lower inclusive bound for `"high"` risk category |
| `ALLOWED_ORIGINS` | `http://localhost:5173,http://127.0.0.1:5173` | Comma-separated CORS allowed origins |

## 4. Service Layer Responsibilities

### `app/services/data.py`
- **`get_dataset()`** (cached via `@lru_cache(maxsize=1)`): Validates file existence, reads CSV with explicit string dtypes for `session_id`, `customer_id`, `pincode`, checks all `REQUIRED_COLUMNS` (30 columns), parses `session_timestamp` as UTC, and validates non-null binary `0`/`1` labels in `cart_abandoned` (`int8`).
- **`simulator_defaults()`**: Computes dataset medians for the 11 numeric features (rounding integer fields) and modes for the 12 categorical features (normalizing binary flags to `bool`).
- **`overview()`, `dataset_columns()`, `eda_summary()`, `eda_charts()`, `feature_analytics()`**: Compute live dataset statistics, histograms, segment abandonment rates, and numeric correlation matrix.

### `app/services/training.py`
- **`chronological_splits()`**: Deduplicates `session_id`, sorts stably by `["session_timestamp", "session_id"]`, splits 70/15/15, subdivides validation chronologically into thirds (`tuning_validation`, `calibration_validation`, `threshold_validation`), and purges overlapping `customer_id`s from later partitions.
- **`train_models(tuning_trials=3)`**: Runs Optuna TPE hyperparameter search per algorithm, fits final bundles, calibrates probabilities (Platt vs. isotonic), chooses operating thresholds via balanced accuracy, evaluates test metrics once, generates `drift_baseline.joblib`, and writes `manifest.json`.
- **`available_models()` & `load_model()`**: Verify dataset SHA-256 fingerprint match before loading artifacts.
- **`predict_probability()`, `optimize_nudge()`, `global_importance()`, `monitoring_status()`**: Core inference, threshold profit sweep, native importance, and PSI drift calculation.

### `app/services/explain.py`
- **`explain(model_name, feature_values)`**: Returns top-10 TreeSHAP feature contributions for a single session on `xgboost` or `catboost` (raises `ValueError` for `adaboost`).
- **`explain_global(model_name)`**: Samples up to `400` rows (`SEED=42`) to compute mean absolute TreeSHAP values for `xgboost` / `catboost`, or returns weighted absolute `LogisticRegression` coefficient importances for `adaboost`.

## 5. Error Handling Semantics

- `FileNotFoundError` (missing CSV or stale/missing model artifacts) -> **HTTP 503** (`Service Unavailable`).
- `ValueError`, `RuntimeError`, `ImportError` (schema errors, invalid model/parameters, missing CatBoost) -> **HTTP 422** (`Unprocessable Entity`).
- Missing prediction ID in `/explain/{prediction_id}` or legacy `dataset_version` mismatch -> **HTTP 404** (`Not Found`).
- Unexpected server exceptions -> logged via `cartsense.api` logger and returned as **HTTP 500**.
