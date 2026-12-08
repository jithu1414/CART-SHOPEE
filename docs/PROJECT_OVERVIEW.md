# CartSense AI — Project Overview

## 1. Introduction

**CartSense AI** is a full-stack e-commerce intelligence and cart abandonment prediction platform built with a React 19 / TypeScript / Vite frontend, a Python 3.12 / FastAPI / SQLAlchemy backend, and a chronological machine learning pipeline featuring AdaBoost, XGBoost, and CatBoost.

The platform analyzes synthetic cart-session data, trains and calibrates binary abandonment classifiers (`cart_abandoned`: `1` = abandoned, `0` = purchase completed), generates global and local model explanations via TreeSHAP (for XGBoost and CatBoost) and weighted coefficient importance (for AdaBoost), evaluates cost-aware nudge threshold scenarios, and logs inference, training, and experiment records to SQLite or PostgreSQL.

> **Important Synthetic Data Notice**
> The primary dataset (`backend/data/cartsense_synthetic_cart_sessions_100k.csv`) contains **100,000 generated synthetic sessions**. All analytics, model metrics, predictions, and nudge scenario estimates reflect synthetic patterns only and **do not represent real customer behavior or production campaign performance**. The `synthetic_nudge_response` column is a synthetic demonstration attribute and is never used as a model feature or causal campaign evidence.

## 2. Core Capabilities (Implemented)

| Area | Implemented Capability | Implementation Location |
|---|---|---|
| **Session & Cohort Analytics** | Dataset quality checks, target distribution, monthly abandonment trends, device/category/visitor/traffic/payment breakdowns, weekend vs. weekday split, and downloadable JSON EDA report | `backend/app/services/data.py`, `frontend/src/pages/DashboardHome.tsx`, `Analytics.tsx`, `CustomerInsights.tsx` |
| **Chronological ML Pipeline** | Strict 70/15/15 chronological split by `session_timestamp`, repeated `customer_id` purging across partitions, Optuna TPE hyperparameter tuning on validation PR-AUC, Platt vs. isotonic probability calibration, and operating threshold selection | `backend/app/services/training.py`, `backend/training/train.py` |
| **Three-Model Comparison** | Trains and compares **AdaBoost** (`LogisticRegression` base estimator), **XGBoost** (`XGBClassifier`), and **CatBoost** (`CatBoostClassifier`) on held-out test metrics | `backend/app/services/training.py`, `frontend/src/pages/Models.tsx` |
| **Live Prediction Simulator** | Five-input quick simulator (`cart_value_inr`, `items_in_cart`, `product_category`, `visitor_type`, `coupon_used`) backed by dataset-derived median/mode defaults for the remaining 18 features | `backend/app/api/routes.py`, `frontend/src/pages/Simulator.tsx`, `DashboardHome.tsx` |
| **Explainability (SHAP)** | Global and per-prediction TreeSHAP explanations for XGBoost and CatBoost; weighted absolute `LogisticRegression` coefficient importance for AdaBoost | `backend/app/services/explain.py`, `frontend/src/pages/FeatureImportance.tsx`, `Simulator.tsx` |
| **Nudge Scenario & A/B Evaluation** | Threshold profit sweep (`0.00`–`1.00`) over validation predictions with configurable nudge cost, order margin, and assumed recovery rate, plus a two-proportion z-test evaluator for genuinely randomized A/B experiments | `backend/app/services/training.py`, `backend/app/api/routes.py`, `frontend/src/pages/Nudges.tsx` |
| **Monitoring & Persistence** | Request latency/error middleware, SQLAlchemy persistence (`predictions`, `training_runs`, `model_metrics`, `model_versions`, `audit_logs`, etc.), and exploratory Population Stability Index (PSI) feature drift checks | `backend/app/main.py`, `backend/app/models/records.py`, `backend/app/services/training.py` |

## 3. Technology Stack

- **Frontend:** React 19 (`^19.0.0`), TypeScript (`~5.7.2`), Vite (`^6.0.7`), Tailwind CSS (`^3.4.17`), Framer Motion (`^12.0.0`), Recharts (`^2.15.0`), Lucide React (`^0.468.0`), React Router DOM (`^7.0.0`).
- **Backend:** Python 3.12, FastAPI (`>=0.115`), Uvicorn (`>=0.30`), Pydantic (`>=2.5` via `pydantic-settings`), SQLAlchemy (`>=2.0`), `psycopg[binary]` (`>=3.2`).
- **Machine Learning:** `pandas`, `numpy`, `scikit-learn`, `xgboost`, `catboost`, `optuna`, `shap`, `joblib`.
- **Database:** SQLite (`backend/cartsense.db` default for local development) or PostgreSQL 16 (`postgres:16-alpine` via `docker-compose.yml` or `DATABASE_URL`).
- **Testing & Deployment:** `pytest`, Docker / Docker Compose, Nginx (`nginx:1.27-alpine` for production frontend static serving), PowerShell launchers (`start-dev.ps1`, `backend/start.ps1`, `frontend/start.ps1`).

## 4. Documentation Map

- [Problem Statement](PROBLEM_STATEMENT.md) & [Objectives and Scope](OBJECTIVES_AND_SCOPE.md)
- [System Architecture](SYSTEM_ARCHITECTURE.md), [Frontend Architecture](FRONTEND_ARCHITECTURE.md), [Backend Architecture](BACKEND_ARCHITECTURE.md), & [Database Design](DATABASE_DESIGN.md)
- [Dataset Documentation](DATASET_DOCUMENTATION.md), [Machine Learning Workflow](MACHINE_LEARNING_WORKFLOW.md), & [Model Evaluation](MODEL_EVALUATION.md)
- [API Documentation](API_DOCUMENTATION.md), [Prediction Workflow](PREDICTION_WORKFLOW.md), [SHAP Explainability](SHAP_EXPLAINABILITY.md), & [Nudge Optimization](NUDGE_OPTIMIZATION.md)
- [Installation Guide](INSTALLATION_GUIDE.md), [Testing Guide](TESTING_GUIDE.md), [Known Issues](KNOWN_ISSUES.md), & [Project Ideas and Future Scope](PROJECT_IDEAS_AND_FUTURE_SCOPE.md)
