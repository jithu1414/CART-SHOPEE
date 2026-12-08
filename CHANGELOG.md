# Changelog

## [2.0.0] — CartSense AI Synthetic Cart-Session Platform & Complete Export

### Verified Current State (`backend/app/main.py` v2.0.0)
- **Dataset Upgrade (`synthetic-cart-v1`):** Transitioned from legacy 12,330-row UCI `online_shoppers_intention.csv` (`Revenue` target) to deterministic 100,000-row, 30-column synthetic dataset `cartsense_synthetic_cart_sessions_100k.csv` (`cart_abandoned` binary target, `RANDOM_SEED = 2026`).
- **Leakage Safeguards:** Excluded 7 columns (`session_id`, `customer_id`, `session_timestamp`, `pincode`, `purchase_completed`, `synthetic_nudge_response`, `cart_abandoned`) from the 23-feature training matrix; enforced `SessionFeatures` `extra="forbid"` validation.
- **Chronological & Customer-Disjoint Evaluation:** Implemented 70/15/15 chronological splitting by `session_timestamp`, 3-way validation subdivision (`tuning_validation`, `calibration_validation`, `threshold_validation`), and cross-partition `customer_id` purging.
- **ML Pipeline & Calibration:** Trained AdaBoost (`LogisticRegression` base), XGBoost (`XGBClassifier`), and CatBoost (`CatBoostClassifier`) with Optuna TPE tuning (10 trials/model in persisted `manifest.json`), Platt vs. isotonic calibration comparison, balanced-accuracy operating thresholds, and SHA-256 dataset fingerprinting.
- **Explainability & Nudge Guardrails:** Added TreeSHAP global/local explanations for XGBoost and CatBoost, weighted coefficient importance for AdaBoost, cost-aware threshold sweep (`POST /api/nudge/optimize`), randomized A/B z-test evaluator (`POST /experiments/nudges/evaluate`), and exploratory PSI drift monitoring (`GET /api/monitoring/status`).
- **Database Migration:** Added idempotent SQLAlchemy schema migration (`abandonment_probability`, `predicted_cart_abandoned`, `inference_latency_ms`, `dataset_version`) preserving legacy rows while isolating `synthetic-cart-v1` metrics.
- **Frontend Workspace:** React 19 + TypeScript + Vite SPA with `DashboardHome`, `Analytics`, `CustomerInsights`, `Models`, `Simulator`, `FeatureImportance`, `Nudges`, and `Utility` routes.

### Export & Documentation Package (2026-12-08)
- Verified all 15 `pytest` tests passing (`68.73s`) and frontend `tsc -b && vite build` succeeding (`8.44s`).
- Created comprehensive `docs/` technical documentation suite (18 documents), updated `README.md`, and added `PROJECT_FILE_INVENTORY.md` and `CHANGELOG.md`.
- Packaged clean project into `CartSense_AI_Complete_Project.zip` excluding `node_modules`, `.venv`, caches, `dist/`, `*.db`, and backup archives.
