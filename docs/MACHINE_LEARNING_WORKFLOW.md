# Machine Learning Workflow

## 1. End-to-End Pipeline (`backend/app/services/training.py`)

```mermaid
flowchart TD
    A["Load 30-column CSV\n(data.get_dataset)"] --> B["Deduplicate session_id\nSort by session_timestamp, session_id"]
    B --> C["Chronological 70 / 15 / 15 Split"]
    C --> D["Purge Overlapping customer_id\nfrom Later Partitions"]
    D --> E1["train (70,000)"]
    D --> E2["tuning_validation (5,000)"]
    D --> E3["calibration_validation (5,000)"]
    D --> E4["threshold_validation (5,000)"]
    D --> E5["test (15,000)"]
    E1 --> F["Optuna TPE Tuning\n(Maximize tuning_validation PR-AUC)"]
    E2 --> F
    F --> G["Refit Best Params Bundle\n(Training-only preprocessing)"]
    G --> H["Compare Platt vs. Isotonic Calibration\n(Select lowest Brier score on calibration_validation)"]
    E3 --> H
    H --> I["Select Operating Threshold\n(Maximize balanced_accuracy on threshold_validation)"]
    E4 --> I
    I --> J["Single Held-Out Evaluation on test\nPersist .joblib bundles & manifest.json"]
    E5 --> J
```

## 2. Chronological 70/15/15 Split & Customer Purging

Implemented in `chronological_splits(frame)`:
1. Drops rows with missing `session_timestamp`, deduplicates `session_id` (`keep="first"`), and performs a stable sort by `["session_timestamp", "session_id"]`.
2. Assigns chronological boundaries: `0..70%` (`train`), `70%..85%` (`validation`), `85%..100%` (`test`).
3. **Customer Purging (Outer Partitions):** Removes any `customer_id` appearing in `train` from `validation`, and removes any `customer_id` appearing in `train ∪ validation` from `test`.
4. **Validation Subpartitioning:** Splits `validation` chronologically into three equal thirds (`tuning_validation`, `calibration_validation`, `threshold_validation`) and again purges overlapping `customer_id`s from later thirds.
5. **Integrity Assertions:** Verifies that all 5 partitions are non-empty, each contains both `cart_abandoned` classes (`0` and `1`), and pairwise intersections of `customer_id` sets across all 5 partitions are empty.

In the 100K synthetic dataset (`generate_synthetic_dataset.py` allocates disjoint customer ID pools to each of the 5 chronological slices), `customer_overlap_purged` is `0`, yielding exact counts: `train = 70,000`, `tuning_validation = 5,000`, `calibration_validation = 5,000`, `threshold_validation = 5,000`, and `test = 15,000`.

## 3. Feature Normalization & Preprocessing

- **Category Normalization (`_normalize_features`):**
  - Binary flags (`coupon_used`, `stock_available`, `is_weekend`) are standardized across `bool`, `int`, and string representations (`True`/`1`/`yes` -> `"1"`, `False`/`0`/`no` -> `"0"`, `NaN` -> `"__missing__"`).
  - All other categorical columns are stripped, lowercased, and missing values filled with `"__missing__"`.
- **AdaBoost & XGBoost Preprocessing (`_preprocessor()`):**
  - Fitted **only** on `x_train`:
    - `numeric` pipeline: `SimpleImputer(strategy="median")` -> `StandardScaler()`
    - `categorical` pipeline: `SimpleImputer(strategy="constant", fill_value="__missing__")` -> `OneHotEncoder(handle_unknown="ignore")`
- **CatBoost Preprocessing (`_catboost_frame()`):**
  - Preserves native categorical columns (`cat_features=CATEGORICAL_FEATURES`) without one-hot encoding or scaling.

## 4. Model Families & Optuna Search Spaces

Class imbalance is handled using `scale_pos_weight = sum(y_train == 0) / max(sum(y_train == 1), 1)` for XGBoost, `auto_class_weights="Balanced"` for CatBoost, and `class_weight="balanced"` on AdaBoost's base `LogisticRegression`.

Optuna uses `TPESampler(seed=42)` to maximize `average_precision_score` (PR-AUC) on `tuning_validation`:

| Model | Estimator Architecture | Optuna Hyperparameter Search Space |
|---|---|---|
| **AdaBoost** | `AdaBoostClassifier` wrapping `LogisticRegression(class_weight="balanced", max_iter=1000, solver="lbfgs")` | `n_estimators` (`80`–`320`, step `40`), `learning_rate` (`0.03`–`1.0`, log), `C` (`0.01`–`10.0`, log). Trials failing with `"worse than random"` are pruned (`optuna.TrialPruned`). |
| **XGBoost** | `XGBClassifier(tree_method="hist", eval_metric="logloss", early_stopping_rounds=40)` | `n_estimators` (`120`–`420`, step `60`), `learning_rate` (`0.02`–`0.2`, log), `max_depth` (`3`–`8`), `min_child_weight` (`1`–`10`), `subsample` (`0.7`–`1.0`), `colsample_bytree` (`0.7`–`1.0`), `reg_lambda` (`0.1`–`10`, log). |
| **CatBoost** | `CatBoostClassifier(boosting_type="Ordered", auto_class_weights="Balanced", early_stopping_rounds=40)` | `iterations` (`150`–`450`, step `50`), `learning_rate` (`0.02`–`0.2`, log), `depth` (`4`–`8`), `l2_leaf_reg` (`1`–`10`, log). |

## 5. Probability Calibration & Threshold Selection

1. **Calibration (`_calibrator_options`):**
   - Evaluates raw probabilities on `calibration_validation`, clipped to `[1e-6, 1 - 1e-6]`.
   - Fits **Platt scaling** (`LogisticRegression` on logit-transformed probabilities) and **Isotonic regression** (`IsotonicRegression(out_of_bounds="clip")`).
   - Selects whichever calibrator achieves the lower `brier_score_loss` on `calibration_validation`.
2. **Threshold Selection (`_best_classification_threshold`):**
   - Evaluates calibrated probabilities on `threshold_validation` and selects the probability threshold maximizing `balanced_accuracy_score` (breaking ties in favor of higher thresholds).
3. **Model Selection:**
   - Across the three trained models, `selected_model` is chosen by highest `validation_pr_auc` on `tuning_validation`—prior to inspecting test-set metrics.

## 6. Artifact Persistence (`backend/artifacts/`)

For each model `<name>` in `{adaboost, xgboost, catboost}`, `train_models()` writes:
- `<name>.joblib`: `{"estimator": ..., "preprocessor": ..., "features": FEATURES}`
- `<name>_calibration.joblib`: `{"method": "platt" | "isotonic", "estimator": ...}`
- `<name>_validation.joblib`: `{"y": y_threshold, "probabilities": threshold_raw}` (used by `optimize_nudge`)
- `<name>_test.joblib`: `{"y": y_test, "probabilities": test_probabilities}`
- `drift_baseline.joblib`: 10-quantile numeric bin edges/proportions and top-20 categorical distributions computed on `x_train`
- `manifest.json`: SHA-256 dataset fingerprint, split counts, best hyperparameters, Optuna trial history, and held-out test metrics
