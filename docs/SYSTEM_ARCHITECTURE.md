# System Architecture

## 1. High-Level Architecture

CartSense AI follows a three-tier architecture consisting of a single-page React 19 client, a FastAPI REST API + ML inference/training service, and a relational database paired with local Joblib artifact storage.

```mermaid
flowchart LR
    User["User / Analyst Browser"] -->|"HTTP :5173"| Frontend["React 19 + Vite SPA\n(TypeScript, Recharts, Tailwind)"]
    Frontend -->|"REST JSON / CORS\nVITE_API_BASE_URL (:8000)"| API["FastAPI Application\n(app/main.py & routes.py)"]

    subgraph Backend["Backend Services (Python 3.12)"]
        API --> DataSvc["Data & EDA Service\n(app/services/data.py)"]
        API --> TrainSvc["Training, Inference & Drift\n(app/services/training.py)"]
        API --> ExplainSvc["SHAP & Importance Service\n(app/services/explain.py)"]
    end

    DataSvc -->|"Reads & caches CSV"| CSV["backend/data/\ncartsense_synthetic_cart_sessions_100k.csv"]
    TrainSvc -->|"Reads CSV"| CSV
    TrainSvc -->|"Saves / loads .joblib & manifest.json"| Artifacts["backend/artifacts/\nModels, Calibrators, Splits, Drift Baseline"]
    ExplainSvc -->|"Loads bundles & CSV sample"| Artifacts

    API -->|"SQLAlchemy 2.0 ORM"| DB["SQLite (cartsense.db)\nor PostgreSQL 16"]
```

## 2. Runtime & Deployment Topologies

### Local Windows Development (`start-dev.ps1`)
- **Backend:** Python 3.12 virtual environment (`backend/.venv`) running `uvicorn app.main:app --reload --host 127.0.0.1 --port 8000`.
- **Frontend:** Node.js Vite dev server running `npm run dev -- --host 127.0.0.1` on port `5173`.
- **Database:** Local SQLite file at `backend/cartsense.db` (created and migrated automatically on FastAPI startup).
- **Port Guarding:** `start-dev.ps1` probes `http://127.0.0.1:8000/health` and `http://127.0.0.1:5173`, reusing healthy CartSense processes or failing fast if another service occupies either port.

### Containerized Deployment (`docker-compose.yml`)
- **`db` (`postgres:16-alpine`):** Persistent volume `cartsense-postgres` with `pg_isready` health check.
- **`backend` (`python:3.12-slim`):** Exposes port `8000`, mounts `./backend/data` read-only at `/app/data`, persists artifacts in volume `cartsense-artifacts` (`/app/artifacts`), and connects to PostgreSQL via `postgresql+psycopg://...`.
- **`frontend` (`node:22-alpine` build -> `nginx:1.27-alpine` serve):** Compiles static bundle with `VITE_API_BASE_URL=http://localhost:8000` and serves SPA routes via `try_files $uri $uri/ /index.html` on host port `5173` (container port `80`).

## 3. Artifact Integrity & Guardrails

Every trained artifact set is governed by `backend/artifacts/manifest.json`:
1. `train_models()` computes a SHA-256 digest of `DATA_PATH` and records `dataset_name`, `dataset_sha256`, `target`, `feature_names`, `excluded_features`, `split`, and `results`.
2. `available_models()` verifies that `manifest.json` exists, `DATA_PATH` exists, all three `.joblib` bundles (`adaboost.joblib`, `xgboost.joblib`, `catboost.joblib`) are present, and `dataset_name`, `target`, and `dataset_sha256` match the active dataset.
3. If the dataset is missing or changed (for example, legacy UCI artifacts against the 100K synthetic CSV), `available_models()` returns `trained: false` and prediction/optimization/SHAP endpoints return HTTP `503` instead of serving stale predictions.

## 4. Middleware & Observability

In `backend/app/main.py`:
- **Lifespan hook:** Calls `migrate_schema()` on startup to create tables and apply idempotent column migrations on `predictions`.
- **CORS middleware:** Restricts origins to `ALLOWED_ORIGINS` (`http://localhost:5173,http://127.0.0.1:5173` by default) and methods `GET`, `POST`.
- **Request tracking middleware (`track_requests`):** Increments `REQUESTS["total"]` and `REQUESTS["errors"]`, retains the latest 1,000 request latencies in `REQUESTS["latencies_ms"]`, and attaches `X-Process-Time-Ms` response headers.
