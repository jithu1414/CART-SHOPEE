# Problem Statement

## 1. Domain Context

Online retailers experience significant revenue leakage between cart addition and checkout completion. Identifying sessions with elevated abandonment risk—while understanding which behavioral, cart, payment, and temporal signals correlate with abandonment—helps analytics and growth teams evaluate targeted intervention strategies without resorting to blanket discounting.

## 2. Technical Challenges Addressed by CartSense AI

Building a trustworthy cart-abandonment analytics and prediction platform requires solving several common engineering and machine learning pitfalls:

1. **Data Leakage & Temporal Invalidity:**
   - Random train/test splits leak future session patterns into training and allow the same customer's behavior to appear in both training and evaluation partitions.
   - Post-outcome columns (`purchase_completed`, `synthetic_nudge_response`) and direct identifiers (`session_id`, `customer_id`, high-cardinality `pincode`) can cause severe target leakage or overfitting if left in the feature matrix.

2. **Uncalibrated Probabilities & Imbalanced Thresholding:**
   - Raw classifier scores from boosted ensembles or weighted base estimators do not necessarily reflect true event probabilities, distorting threshold-based cost/benefit analysis.
   - Default `0.50` probability cutoffs ignore class imbalance and asymmetric business costs (nudge cost vs. recovered margin).

3. **Opaque Predictions ("Black-Box" ML):**
   - Operators need both global model drivers and per-session feature attributions to inspect whether model behavior aligns with domain logic, while avoiding conflating model associations with causal effects.

4. **Conflating Abandonment Risk with Nudge Uplift:**
   - High predicted abandonment probability does **not** prove that a user will respond positively to a nudge or yield incremental profit. Scenario planning must explicitly separate assumed recovery rates from measured randomized A/B experiment outcomes.

5. **Safe Schema Evolution from Legacy Implementations:**
   - The repository evolved from an earlier UCI `online_shoppers_intention.csv` purchase-intention prototype (`Revenue` target) to the 100K synthetic cart-session schema (`cart_abandoned` target). Legacy database rows and old model artifacts must not contaminate synthetic-cart metrics or predictions.

## 3. How CartSense AI Addresses These Challenges

- Enforces a strict **30-column schema check** and **23-feature allowlist** (`EXCLUDED_FEATURES` removes identifiers, timestamps, pincode, and post-outcome leakage columns).
- Uses a **chronological 70/15/15 split** with **customer-ID purging** across all partitions and validation subpartitions (`tuning_validation`, `calibration_validation`, `threshold_validation`).
- Validates model artifacts against the active dataset's **SHA-256 fingerprint**, target name, and filename before serving predictions or metrics.
- Calibrates raw probabilities using **Platt scaling vs. isotonic regression** (selected by lowest validation Brier score).
- Separates **scenario profit estimation** (`POST /api/nudge/optimize`) from **randomized causal uplift measurement** (`POST /experiments/nudges/evaluate` requiring `randomized_assignment: true`).
- Tags persisted predictions with `dataset_version = "synthetic-cart-v1"` and runs idempotent SQLite/SQLAlchemy schema migrations at startup.
