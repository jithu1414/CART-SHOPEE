# Model Evaluation

## 1. Latest Training Run Metadata (`backend/artifacts/manifest.json`)

- **Trained At:** `2026-12-07T09:06:47Z`
- **Dataset:** `cartsense_synthetic_cart_sessions_100k.csv` (SHA-256: `5681f7e219222eb88593120f19100e03938be4b69a75734cadeff90169eacc49`)
- **Optuna Trials:** `10` completed trials per model (30 total)
- **Split Counts (after customer purge, `0` purged):** `train = 70,000`, `tuning_validation = 5,000`, `calibration_validation = 5,000`, `threshold_validation = 5,000`, `test = 15,000`
- **Selected Model:** **`xgboost`** (highest validation PR-AUC = `0.697477`)

> **Reminder:** All metrics below are measured on the **synthetic** 15,000-row chronological test partition and do not reflect real-world predictive accuracy.

## 2. Held-Out Test Performance Comparison

| Metric | AdaBoost | XGBoost (Selected) | CatBoost |
|---|---|---|---|
| **Validation PR-AUC (Selection)** | `0.6728` | **`0.6975`** | `0.6960` |
| **Test PR-AUC** | `0.6641` | **`0.6748`** | `0.6718` |
| **Test ROC-AUC** | `0.5594` | **`0.5652`** | `0.5570` |
| **Accuracy** | `0.5521` | `0.5369` | **`0.5709`** |
| **Precision** | **`0.6847`** | `0.6838` | `0.6627` |
| **Recall** | `0.5410` | `0.4985` | **`0.6551`** |
| **F1 Score** | `0.6045` | `0.5766` | **`0.6589`** |
| **Operating Threshold** | `0.6235` | `0.6489` | `0.6371` |
| **Test Log Loss** | **`0.6524`** | `0.6592` | `0.6650` |
| **Test Brier Score** | **`0.2301`** | `0.2304` | `0.2308` |
| **Calibration Method** | `isotonic` | `isotonic` | `isotonic` |
| **Training Time (sec)** | `120.78 s` | **`17.38 s`** | `198.56 s` |
| **Inference Latency / Row** | `0.0170 ms` | `0.0216 ms` | **`0.0147 ms`** |
| **Model Artifact Size** | `16,559 B` (~16 KB) | `92,584 B` (~90 KB) | `266,523 B` (~260 KB) |

## 3. Calibration Impact (Validation `calibration_validation` Subset)

| Model | Selected Calibrator | Uncalibrated Brier -> Calibrated Brier | Uncalibrated Log Loss -> Calibrated Log Loss |
|---|---|---|---|
| **AdaBoost** | `isotonic` | `0.3736` -> `0.2290` | `1.0666` -> `0.6504` |
| **XGBoost** | `isotonic` | `0.2486` -> `0.2280` | `0.6904` -> `0.6477` |
| **CatBoost** | `isotonic` | `0.2503` -> `0.2278` | `0.6937` -> `0.6473` |

## 4. Test-Set Confusion Matrices (`n = 15,000`)

| Model | True Negative (Purchase -> Purchase) | False Positive (Purchase -> Abandoned) | False Negative (Abandoned -> Purchase) | True Positive (Abandoned -> Abandoned) |
|---|---|---|---|---|
| **AdaBoost** | `3,147` | `2,364` | `4,355` | `5,134` |
| **XGBoost** | `3,324` | `2,187` | `4,759` | `4,730` |
| **CatBoost** | `2,347` | `3,164` | `3,273` | `6,216` |

## 5. Best Optuna Hyperparameters (`manifest.json`)

- **AdaBoost:** `{"n_estimators": 160, "learning_rate": 0.8412863932117017, "C": 1.5702970884055387}`
- **XGBoost:** `{"n_estimators": 120, "learning_rate": 0.16231191351941007, "max_depth": 4, "min_child_weight": 6.962700559185838, "subsample": 0.7935133228268233, "colsample_bytree": 0.8560204063533432, "reg_lambda": 1.2399967836846095}`
- **CatBoost:** `{"iterations": 250, "learning_rate": 0.025043908574120786, "depth": 7, "l2_leaf_reg": 2.7551959649510764}`

## 6. Interpreting Test AUC on This Synthetic Dataset

The synthetic generator adds Gaussian noise `N(0, 0.42)` to relatively modest feature coefficients (e.g., `-0.000006 * cart_values`, `+0.012 * discount`, `+0.20 * Mobile`). Consequently, Bayes-optimal separability on the synthetic CSV is moderate (`ROC-AUC ~0.56`, `PR-AUC ~0.67` against a `63.55%` positive base rate), and isotonic calibration substantially reduces probability error—especially for AdaBoost whose raw margin scores are uncalibrated.
