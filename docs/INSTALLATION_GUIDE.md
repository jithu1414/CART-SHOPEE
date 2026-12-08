# Installation Guide

## 1. Prerequisites

- **Python:** `3.12` (`.python-version` specifies `3.12`; `backend/start.ps1` invokes `py -3.12`)
- **Node.js:** `18+` / `22+` with `npm` (Docker uses `node:22-alpine`)
- **Optional (Container Deployment):** Docker Desktop with Docker Compose v2

## 2. Environment Configuration

Copy `.env.example` to `.env` at the repository root (or export variables in your shell):

```powershell
Copy-Item .\.env.example .\.env
```

Default `.env.example` values:
```env
POSTGRES_USER=cartsense
POSTGRES_PASSWORD=replace-with-a-local-secret

# For local development outside Docker:
DATABASE_URL=sqlite:///./cartsense.db
DATA_PATH=./backend/data/cartsense_synthetic_cart_sessions_100k.csv
ARTIFACT_DIR=./backend/artifacts
ALLOWED_ORIGINS=http://localhost:5173
VITE_API_BASE_URL=http://localhost:8000
ABANDONMENT_LOW_RISK=0.35
ABANDONMENT_HIGH_RISK=0.65
```

> **Note:** Replace `POSTGRES_PASSWORD` before running Docker Compose outside local development. When running locally without Docker, `backend/app/core/config.py` defaults to `sqlite:///./cartsense.db` inside `backend/` and allows `http://localhost:5173,http://127.0.0.1:5173`.

## 3. Option A — Quick Start on Windows (`start-dev.ps1`)

1. Ensure Python 3.12 and Node.js are installed.
2. Verify `backend/data/cartsense_synthetic_cart_sessions_100k.csv` is present (it is included in this export). If absent, generate it after installing backend dependencies (see Step 4.2).
3. Run the unified launcher from the repository root:

```powershell
powershell -ExecutionPolicy Bypass -File .\start-dev.ps1
```

This script checks ports `8000` and `5173`, creates `backend/.venv` and installs `backend/requirements.txt` if missing, installs `frontend/node_modules` if missing, and launches FastAPI (`http://127.0.0.1:8000`) and Vite (`http://127.0.0.1:5173`) in separate PowerShell windows.

## 4. Option B — Manual Local Setup

### 4.1 Backend Setup

```powershell
Set-Location backend
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

*(macOS/Linux equivalent: `python3.12 -m venv .venv && source .venv/bin/activate && pip install -r requirements.txt`)*

### 4.2 Regenerate Synthetic Dataset (If Missing)

```powershell
# From backend/ with .venv active:
python -m training.generate_synthetic_dataset
```
Outputs `backend/data/cartsense_synthetic_cart_sessions_100k.csv` (`100,000` rows, `30` columns, ~17.1 MB).

### 4.3 Train ML Models (If `backend/artifacts/` Is Missing or Needs Retraining)

Pre-trained artifacts are included in `backend/artifacts/`. To retrain from scratch (defaults to 3 Optuna trials per model):

```powershell
# From backend/ with .venv active:
python -m training.train
```

### 4.4 Start Backend API Server

```powershell
# From backend/ with .venv active:
python -m uvicorn app.main:app --reload --host 127.0.0.1 --port 8000
```

Interactive OpenAPI docs: `http://127.0.0.1:8000/docs`.

### 4.5 Frontend Setup & Start

In a second terminal:

```powershell
Set-Location frontend
npm install
npm run dev
```

Open `http://localhost:5173`.

To build a production frontend bundle:
```powershell
Set-Location frontend
npm run build
```

## 5. Option C — Docker Compose Deployment

1. Ensure `backend/data/cartsense_synthetic_cart_sessions_100k.csv` exists on the host (the `backend` container mounts `./backend/data:/app/data:ro`).
2. Create `.env` from `.env.example` and update `POSTGRES_PASSWORD`.
3. Build and start all services (`db`, `backend`, `frontend`):

```powershell
docker compose up --build
```

- Frontend (Nginx): `http://localhost:5173`
- Backend API: `http://localhost:8000`
- PostgreSQL 16: internal service `db:5432` backed by `cartsense-postgres` volume; model artifacts stored in `cartsense-artifacts` volume.
- Note: On a fresh Docker volume, trigger initial model training via `POST http://localhost:8000/api/models/train` or from the **Model Lab** UI.
