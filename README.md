# CartSense AI

CartSense AI is an in-place full-stack upgrade of the existing commerce dashboard. It provides synthetic cart-session analytics, chronological evaluation of AdaBoost/XGBoost/CatBoost, calibrated abandonment-risk predictions, SHAP explanations, cost-aware nudge scenarios, and persisted model/API activity.

## Dataset status and meaning

The application expects exactly:

```text
backend/data/cartsense_synthetic_cart_sessions_100k.csv
```

The backend expects this exact filename. If it is missing, generate the deterministic synthetic dataset after the backend dependencies are installed:

```powershell
Set-Location 'C:\Users\ASUS\e commerce\backend'
.\.venv\Scripts\python.exe -m training.generate_synthetic_dataset
```

The generated records are explicitly synthetic. The API reports a missing dataset rather than substituting sample metrics when the CSV is unavailable.

The expected source contains 30 columns and a binary `cart_abandoned` label (`1` = abandoned, `0` = completed purchase). It is synthetic and must not be presented as real customer performance. `synthetic_nudge_response` is a generated demonstration outcome, not measured campaign response and never a model feature.

The model uses 23 session features. It excludes `session_id`, `customer_id`, `session_timestamp`, `pincode`, `purchase_completed`, `synthetic_nudge_response`, and `cart_abandoned`. The timestamp is used only to order temporal partitions; repeated customer IDs are purged between all training, validation, and test subpartitions. Pincodes are omitted to reduce high-cardinality location and privacy risk.

The previous UCI `online_shoppers_intention.csv` remains in `backend/data` as historical material only. The new data path is the default, old model artifacts do not pass the new dataset fingerprint check, and old purchase-intention records are excluded from synthetic-cart dashboard counts.

## Architecture

- **Frontend:** React 19, TypeScript, Vite, Tailwind CSS, Framer Motion, Recharts, Lucide, React Router.
- **Backend:** Python 3.12, FastAPI, Pydantic, SQLAlchemy.
- **ML:** pandas, NumPy, scikit-learn, AdaBoost, XGBoost, CatBoost, Optuna, SHAP, Joblib.
- **Database:** SQLite for local development; PostgreSQL through Docker Compose or `DATABASE_URL`.
- **Persistence:** prediction inputs/outputs, model versions and metrics, training runs, nudge scenarios, explanations, and audit records. Direct customer/session identifiers and pincodes are not stored.

## Windows setup

Use the project-local Python 3.12 environment. If the expected CSV is missing, generate it with the command above after installing backend requirements. Then start the application:

```powershell
Set-Location 'C:\Users\ASUS\e commerce'
powershell -ExecutionPolicy Bypass -File .\start-dev.ps1
```

Open the dashboard at <http://localhost:5173> and the API docs at <http://localhost:8000/docs>. The launcher reuses healthy services rather than starting duplicate servers.

Manual backend setup:

```powershell
Set-Location 'C:\Users\ASUS\e commerce\backend'
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python -m uvicorn app.main:app --reload --host 127.0.0.1 --port 8000
```

Manual frontend setup in a second PowerShell window:

```powershell
Set-Location 'C:\Users\ASUS\e commerce\frontend'
npm install
npm run dev
```

Train from **Model Lab**, or run:

```powershell
Set-Location 'C:\Users\ASUS\e commerce\backend'
.\.venv\Scripts\python.exe -m training.train
```

The API defaults to 3 Optuna trials per model. The dashboard lets you select 1, 2, 3, 5, or 10 trials per model. Model training can take several minutes on CPU, depending on the machine and trial count.

## Evaluation protocol

1. Parse and validate the session timestamp, target, and required 30-column schema.
2. Sort chronologically; assign 70% train, 15% validation, and 15% test.
3. Keep repeated `customer_id` values out of later partitions. The validation partition is further divided chronologically into tuning, calibration, and threshold-selection subsets.
4. Fit imputation, scaling, and one-hot encoding only on training data for AdaBoost/XGBoost. CatBoost keeps categorical features native and handles missing categories explicitly.
5. Tune the permitted three algorithms using Optuna and validation PR-AUC. Use class weighting for XGBoost and CatBoost.
6. Compare uncalibrated predictions against Platt and isotonic calibration on a separate validation subset; choose calibration by validation Brier score.
7. Select the operating threshold using a separate validation subset and the stated scenario-profit formula. Report test-set classification/calibration metrics once after model selection.

Customer purging may make the effective validation/test counts smaller than 15%, particularly if customer IDs repeat often. The exact counts and purged rows are returned with the training results. Synthetic timestamps and outcomes do not establish real-world temporal or business performance.

## Nudge assumptions

The adjustable default assumptions are a ₹30 nudge cost, ₹80 recovered-order margin, and an editable 10% recovery rate. The simplified estimate is:

```text
Profit = TP × (₹80 × recovery_rate − ₹30) − FP × ₹30
```

This is a scenario estimate only. An abandonment probability is not nudge eligibility, an expected response, a recovered purchase, or realized profit. `synthetic_nudge_response` is excluded from model features and is not treated as campaign evidence. Real nudge effectiveness requires randomized treatment/control assignment and measured incremental purchases and profit.

## API endpoints

- `GET /api/health`
- `GET /api/dashboard/summary`
- `GET /api/dataset/overview`
- `GET /api/dataset/columns`
- `GET /api/eda/summary`
- `GET /api/eda/charts`
- `GET /api/simulator/defaults` (dataset-derived context for the five-input simulator)
- `GET /api/models`
- `POST /api/models/train` (`{"tuning_trials": 3}`)
- `GET /api/models/compare`
- `POST /api/predict`
- `POST /api/nudge/optimize`
- `GET /api/shap/global`
- `POST /api/shap/explain`
- `GET /api/monitoring/status`
- `GET /docs` for interactive OpenAPI documentation

Compatibility paths for existing dashboard/API clients are retained for health, model listing/training, analytics, prediction, threshold scenarios, and saved prediction explanations.

## Dashboard navigation

The responsive frontend groups the existing routes into Dashboard, Session Analysis, Customer Insights, Model Lab, Prediction Simulator, Feature Importance, Nudge Optimization, and Settings. The legacy `/training`, `/profit`, and `/thresholds` routes remain available. The simulator exposes cart value, item count, product category, visitor type, and coupon use; its remaining model fields are populated from dataset medians and most-common values returned by the API.

## Database and deployment

SQLite is used by default for local operation. Set `DATABASE_URL` to use PostgreSQL. Existing SQLite prediction tables are extended idempotently at application startup while retaining legacy rows; legacy rows are not counted as synthetic-cart activity.

For Docker:

```powershell
Set-Location 'C:\Users\ASUS\e commerce'
Copy-Item .\.env.example .\.env
# Add the CSV at backend\data before launching.
docker compose up --build
```

The Compose backend mounts `backend/data` read-only and uses the configured synthetic CSV path. Replace the example PostgreSQL password before using Docker beyond local development.

## Tests and reports

```powershell
Set-Location 'C:\Users\ASUS\e commerce\backend'
.\.venv\Scripts\python.exe -m pytest .\tests -q
.\.venv\Scripts\python.exe -m training.generate_eda
Set-Location ..\frontend
npm run build
```

The API EDA report is generated from the currently configured CSV. `reports/eda_summary_uci_legacy.json` is a historical UCI report, not a result for the synthetic dataset.

## Current validation boundary

The tests cover synthetic-data split rules, binary-feature normalization, data-derived analytics, and simulator defaults. Model metrics and predictions are only available when the dataset and trained model artifacts are present. Synthetic results are not evidence of production performance; PSI is not representative production drift unless a representative post-training data stream exists.
