# Objectives and Scope

## 1. Project Objectives

1. **Deterministic Synthetic Data Benchmarking:** Provide a reproducible 100,000-row synthetic cart-session dataset (`cartsense_synthetic_cart_sessions_100k.csv`) with explicit timestamp ordering, customer IDs, and realistic e-commerce attributes.
2. **Leakage-Resistant ML Pipeline:** Train and compare AdaBoost, XGBoost, and CatBoost using training-only preprocessing, chronological splitting, customer-disjoint partitions, and Optuna validation tuning.
3. **Calibrated Probability & Threshold Selection:** Compare Platt and isotonic calibration on an isolated validation slice and select operating thresholds on a separate validation slice before evaluating the held-out test set once.
4. **Transparent Explainability:** Deliver TreeSHAP global and local feature contributions for tree models (XGBoost, CatBoost) and weighted coefficient importance for AdaBoost.
5. **Cost-Aware Scenario Planning & Uplift Guardrails:** Provide an interactive threshold profit-sweep tool paired with explicit disclaimers and a dedicated randomized A/B experiment evaluator.
6. **Production-Style Full-Stack Persistence:** Persist training runs, model versions, metrics, predictions, explanations, nudge scenarios, and audit logs via SQLAlchemy (SQLite locally, PostgreSQL in Docker), exposed through a typed FastAPI service and React 19 dashboard.

## 2. In-Scope (Implemented)

- Deterministic synthetic dataset generator (`backend/training/generate_synthetic_dataset.py`).
- EDA computation endpoints and downloadable JSON report (`GET /api/eda/summary`, `GET /api/eda/charts`, `GET /api/eda/report`).
- Automated three-model training, Optuna tuning, calibration, threshold selection, and Joblib artifact persistence (`POST /api/models/train`, `backend/training/train.py`).
- Real-time single-session prediction endpoint (`POST /api/predict`) and five-input simulator UI backed by dataset medians/modes (`GET /api/simulator/defaults`).
- Global and local explainability endpoints (`GET /api/shap/global`, `POST /api/shap/explain`, `GET /explain/{prediction_id}`).
- Nudge threshold optimization sweep (`POST /api/nudge/optimize`) and randomized A/B uplift evaluator (`POST /experiments/nudges/evaluate`).
- Exploratory PSI drift monitoring over persisted simulator inputs (`GET /api/monitoring/status`).
- Multi-page responsive React 19 dashboard with dark/light surfaces, Recharts visualizations, and keyboard-accessible search (`Ctrl+K`).

## 3. Out-of-Scope / Explicit Boundaries

- **Real Customer Data or Production Telemetry:** No live e-commerce store connector, clickstream ingestion pipeline, or real customer PII is integrated.
- **Automated Nudge Delivery:** The platform scores scenarios and simulates threshold economics; it does not dispatch emails, SMS, push notifications, or in-app coupons.
- **Causal Uplift Modeling:** Models predict `P(cart_abandoned = 1 | features)`, not Conditional Average Treatment Effect (CATE). `synthetic_nudge_response` is never modeled.
- **Authentication / Multi-Tenancy:** Although a `users` ORM table exists in `backend/app/models/records.py`, no login, JWT/session auth, or role-based access control is enforced on routes.
- **Production Streaming Drift:** PSI uses up to 1,000 persisted simulator predictions (`>= 30` required) and explicitly warns that simulator submissions are not a representative production data stream.
