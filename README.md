# CartSense AI — E-Commerce Intelligence & Universal One-Click AutoML Platform

**CartSense AI** is a full-stack machine learning and analytics platform designed to make cart abandonment prediction, dataset exploration, and automated machine learning simple and accessible for both business teams and ML engineers.

Built with **React 19, TypeScript, Vite, Python 3.12, FastAPI, SQLAlchemy, AdaBoost, XGBoost, CatBoost, Optuna, and SHAP**, it unites two complete workflows behind a clean, calm interface:

1. **E-Commerce Cart Intelligence (`Demo 100K Workspace`):** Leakage-guarded chronological evaluation of AdaBoost, XGBoost, and CatBoost on a 100K synthetic cart dataset, real-time abandonment checking, plain-English TreeSHAP explanations, and cost-aware nudge planning.
2. **Universal Dataset & One-Click AutoML Studio:** Upload isolated **CSV, XLSX, or XLS** files for automatic schema/quality profiling, task detection (**Classification, Regression, Clustering, Time-Series Forecasting, Anomaly Detection**), background multi-model AutoML training with safe cancellation, global/local SHAP explainability, training run history, and JSON intelligence reports.

> **Important Synthetic Data Notice**
> The built-in demo dataset (`backend/data/cartsense_synthetic_cart_sessions_100k.csv`) is **100% synthetic** (`100,000` sessions, `30` columns, binary `cart_abandoned` target). Model metrics, abandonment probabilities, and nudge profit curves describe synthetic patterns only and **must not be presented as real customer performance**. `synthetic_nudge_response` is a demonstration-only column, never a model feature and never measured campaign evidence.

---

## Key Capabilities & Screens

- **Home (`/`):** Greeting, quick action cards, simple KPI summary, top abandonment reasons, and guided next steps — adapting seamlessly to either Demo Data or any uploaded dataset.
- **Add Data (`/add-data`, `/datasets`):** Drag-and-drop CSV/Excel upload (`CSV`, `XLSX`, `XLS` up to 50 MB), instant data checks, demo workspace toggle, dataset renaming/removal, and optional advanced task/target overrides.
- **Training Progress (`/training-progress`):** Non-blocking background pipeline tracker (*Checking your data → Preparing your data → Training models → Comparing results → Preparing your dashboard*) with per-model progress and safe cancellation.
- **Check a Cart (`/check-cart`, `/simulator`):** Interactive 5-control cart checker (cart value slider, item stepper, category pills, visitor toggle, coupon switch) with a semicircular risk gauge, model-backed probability, local SHAP reasons, and recommended next step. Adapts dynamically for uploaded datasets.
- **Why Carts Are Left (`/why-abandoned`, `/explain`, `/features`):** Ranked factor bars and plain-English takeaways backed by `TreeSHAP` / `LinearSHAP` and feature importance, with expandable technical SHAP details and dependence scatter plots.
- **Plan a Nudge (`/plan-nudge`, `/nudges`):** Estimate offer costs, recovery value, and scenario profit using explicit recovery assumptions, plus an expandable threshold profit curve and randomized A/B test calculator.
- **Models (`/models`):** Highlights the selected best model, effort presets (**Quick / Balanced / Thorough**), task-specific model comparisons, trustworthiness checklist, and expandable technical metrics (splits, calibration, confusion matrices, regression residuals).
- **Insights, Analytics & Reports (`/insights`, `/sessions`, `/predictions`, `/history`, `/reports`, `/settings`):** Segment comparisons, saved prediction ledger, per-dataset training run history, system monitoring, and downloadable JSON reports.

---

## Tech Stack

- **Frontend:** React 19, TypeScript, Vite, Recharts, Lucide Icons, custom warm cream & orange UI (`#FAF7F2` / `#FFFFFF` / `#FF6B35`)
- **Backend:** Python 3.12, FastAPI, Pydantic, SQLAlchemy ORM (SQLite local default / PostgreSQL via `DATABASE_URL`)
- **Machine Learning & AutoML:** scikit-learn, XGBoost, CatBoost, AdaBoost, Optuna, `statsmodels` (ARIMA / Holt-Winters), SHAP, Joblib

---

## Quick Start (Windows / Local)

If `backend/data/cartsense_synthetic_cart_sessions_100k.csv` is not present after cloning, generate it once after installing dependencies:

```powershell
# 1. Backend setup
Set-Location backend
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt

# Generate synthetic 100K commerce dataset (excluded from Git for repo cleanliness)
python -m training.generate_synthetic_dataset

# Train default CartSense models (AdaBoost, XGBoost, CatBoost)
python -m training.train

# Start API server
python -m uvicorn app.main:app --reload --host 127.0.0.1 --port 8000
```

In a second terminal:

```powershell
# 2. Frontend setup
Set-Location frontend
npm install
npm run dev
```

Or launch both together via Windows script:

```powershell
powershell -ExecutionPolicy Bypass -File .\start-dev.ps1
```

- **App URL:** `http://localhost:5173`
- **Swagger / OpenAPI Docs:** `http://localhost:8000/docs`

### Docker Compose (Optional)

```powershell
Copy-Item .\.env.example .\.env
# Generate backend/data/cartsense_synthetic_cart_sessions_100k.csv first
docker compose up --build
```

---

## Dataset & ML Safeguards

- **Commerce Feature Leakage Prevention:** Out of 30 columns in the 100K dataset, `23` predictive features are used while `session_id`, `customer_id`, `session_timestamp`, `pincode`, `purchase_completed`, `synthetic_nudge_response`, and `cart_abandoned` are strictly excluded from model inputs.
- **Chronological Splitting & Customer Purging:** `70 / 15 / 15` chronological train/validation/test partitions with repeated `customer_id` purging across splits, Optuna hyperparameter tuning on validation PR-AUC, and Platt/Isotonic probability calibration selected by validation Brier score.
- **Universal Dataset Isolation:** Uploaded datasets store raw files under `backend/data/uploads/<dataset_id>/` and artifacts under `backend/artifacts/datasets/<dataset_id>/`. Failed or cancelled AutoML runs never overwrite an already working `active_run_id`.

---

## API Overview

### Commerce & Monitoring Routes
- `GET /api/health`
- `GET /api/dashboard/summary`
- `GET /api/dataset/overview` & `GET /api/dataset/columns`
- `GET /api/eda/summary`, `GET /api/eda/charts`, `GET /api/eda/report`
- `GET /api/simulator/defaults`
- `GET /api/models`, `POST /api/models/train`, `GET /api/models/compare`
- `POST /api/predict` & `GET /analytics/recent-predictions`
- `POST /api/nudge/optimize` & `POST /experiments/nudges/evaluate`
- `GET /api/shap/global` & `POST /api/shap/explain`
- `GET /api/monitoring/status`

### Universal Dataset & One-Click AutoML Routes
- `GET /api/datasets` & `POST /api/datasets/upload`
- `GET /PATCH /DELETE /api/datasets/{dataset_id}`
- `GET /api/datasets/{dataset_id}/preview` & `GET /api/datasets/{dataset_id}/profile`
- `POST /api/datasets/{dataset_id}/tasks/analyze`
- `POST /api/datasets/{dataset_id}/train` & `POST /api/datasets/{dataset_id}/analyze-train`
- `GET /api/datasets/{dataset_id}/jobs/latest`, `GET /api/datasets/{dataset_id}/jobs/{run_id}`, `POST /api/datasets/{dataset_id}/jobs/{run_id}/cancel`
- `GET /api/datasets/{dataset_id}/runs`, `GET /api/datasets/{dataset_id}/explain`, `GET /api/datasets/{dataset_id}/dashboard`
- `POST /api/datasets/{dataset_id}/predict`, `GET /api/datasets/{dataset_id}/predictions`, `GET /api/datasets/{dataset_id}/report`

---

## Verification

```powershell
# Backend tests (21 tests across commerce & universal AutoML suites)
Set-Location backend
.\.venv\Scripts\python.exe -m pytest .\tests ..\tests -q

# Frontend TypeScript check & Vite production bundle
Set-Location ..\frontend
npm run build
```

---

## Technical Documentation (`docs/`)

Full architecture, database schema, dataset documentation, ML workflow, API payloads, SHAP explainability, and setup guides are included in [`docs/`](docs/PROJECT_OVERVIEW.md).
