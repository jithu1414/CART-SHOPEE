# Testing Guide

## 1. Test Suite Overview

CartSense AI includes two `pytest` suites covering dataset schema validation, leakage exclusions, binary normalization, chronological customer-disjoint splitting, threshold optimization, end-to-end API flows, and SQLite schema migration, plus TypeScript/Vite build verification for the frontend.

| Test File | Scope |
|---|---|
| `backend/tests/test_dashboard_data.py` | Simulator median/mode defaults, session activity/weekend EDA metrics, binary categorical normalization (`True`/`1`, `False`/`0`) |
| `backend/tests/test_training_data.py` | AdaBoost weighted absolute `LogisticRegression` coefficient importance, full 100K synthetic dataset customer-disjoint splits (`0` purged), balanced-accuracy threshold selection |
| `tests/test_backend_data.py` | 30-column schema & 23-feature leakage exclusions, missing-column `ValueError`, missing-dataset `503` degradation, SQLite `migrate_schema()` migration, customer-overlap purging, Pydantic `extra="forbid"` rejection, profit sweep positive class check, 1-trial training of all 3 models, and end-to-end API route + SQLAlchemy flow |

## 2. Running Backend Tests

From `backend/` (with `.venv` active or explicit venv Python):

```powershell
Set-Location backend
.\.venv\Scripts\python.exe -m pytest .\tests ..\tests -q
```

### Verified Test Execution Output (Before Export)
Running `.\.venv\Scripts\python.exe -m pytest .\tests ..\tests -q` against the source repository completed with:
- **Result:** `15 passed in 68.73s` (`0` failed, `0` skipped)
- Note: `test_backend_data.py` runs `train_models(tuning_trials=1)` on a 200-row temporary fixture in `tmp_path` and `test_training_data.py` runs `generate_dataset()` + `chronological_splits()` on 100,000 rows in memory, so full suite execution takes ~60–75 seconds on CPU.

## 3. Running Frontend Build & Type Check

From `frontend/`:

```powershell
Set-Location frontend
npm run build
```

### Verified Frontend Build Output (Before Export)
Running `tsc -b && vite build` completed with:
- **Result:** Exit code `0`, `2020 modules transformed`, built in `8.44s`.
- Note: `package.json` does not configure a Jest/Vitest unit test runner; verification consists of strict TypeScript compilation (`tsc -b` with `strict: true`, `noUnusedLocals: true`, `noUnusedParameters: true`) and Vite production bundling.

## 4. Generating Static EDA Report

To populate `reports/eda_summary.json` from the active 100K synthetic CSV:

```powershell
Set-Location backend
.\.venv\Scripts\python.exe -m training.generate_eda
```

## 5. Manual API Smoke Checks

Once the backend is running on `http://127.0.0.1:8000`:

1. `GET /api/health` -> verify `"status": "ok"`, `"dataset_available": true`, `"models_trained": true`.
2. `GET /api/models` -> verify `selected_model` and metrics for `adaboost`, `xgboost`, `catboost`.
3. `GET /api/simulator/defaults` -> fetch valid 23-feature payload.
4. `POST /api/predict` -> submit simulator payload and confirm `prediction_id` persists across `GET /analytics/recent-predictions`.
5. `POST /api/nudge/optimize` with `{"recovery_rate": 0.5, "nudge_cost": 30, "recovered_order_margin": 80}` -> verify threshold sweep and profit curve.
