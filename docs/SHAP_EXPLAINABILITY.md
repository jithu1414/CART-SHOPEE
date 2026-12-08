# SHAP Explainability

## 1. Implementation (`backend/app/services/explain.py`)

CartSense AI provides both **global feature importance** (`GET /api/shap/global`) and **local per-prediction explanations** (`POST /api/shap/explain`, `GET /explain/{prediction_id}`).

| Model | Global Method | Local Method | Implementation Notes |
|---|---|---|---|
| **XGBoost** | `TreeSHAP` (`shap.TreeExplainer`) | `TreeSHAP` (`shap.TreeExplainer`) | Computed on `ColumnTransformer`-encoded features; one-hot encoded columns are summed back or displayed individually (`device_type_mobile`, `coupon_used_0`, etc.) |
| **CatBoost** | `TreeSHAP` (`Pool(..., type="ShapValues")`) | `TreeSHAP` (`Pool(..., type="ShapValues")`) | Uses CatBoost's native TreeSHAP implementation directly on the 23 normalized features (`shap_values[:, :-1]` drops the expected value bias column) |
| **AdaBoost** | Weighted absolute `LogisticRegression` coefficients (`available: false` for SHAP) | Unsupported (raises HTTP `422`) | AdaBoost wraps `LogisticRegression` base estimators; `explain_global("adaboost")` delegates to `training.global_importance("adaboost")` and explicitly labels the result as non-SHAP |

## 2. Global Explanations (`explain_global`)

- For **XGBoost** and **CatBoost**, `explain_global()` draws a reproducible sample of `min(400, len(dataset))` rows (`SHAP_SAMPLE_SIZE = 400`, `SEED = 42`) from the 100K CSV.
- Computes `mean(|SHAP_i|)` across the 400-row sample, removes `numeric__` and `categorical__` ColumnTransformer prefixes, sums duplicate keys, sorts descending, and returns the top `20` features.
- The frontend `FeatureImportance.tsx` page displays the top 5 features normalized as relative shares within those 5 features, alongside a prominent notice that feature contributions reflect **model associations on synthetic data, not causal effects**.

## 3. Local Explanations (`explain`)

- Given a single 23-feature payload, `explain()` computes SHAP values for that session, sorts by `abs(contribution)` descending, and returns the top `10` features.
- **Sign Interpretation:**
  - **Positive contribution (`> 0`):** Pushes the model score toward `cart_abandoned = 1` (higher abandonment risk).
  - **Negative contribution (`< 0`):** Pushes the model score toward `cart_abandoned = 0` (purchase completion).
- **Important Caveat:** For XGBoost, local contributions correspond to the transformed feature space (so one-hot features such as `device_type_mobile` or `coupon_used_0` appear at the encoded level), whereas for CatBoost, contributions correspond directly to the 23 raw feature names. Also, `TreeSHAP` explains the **uncalibrated tree ensemble output** (log-odds / margin) before the isotonic calibrator maps the score to calibrated probability.
- When `GET /explain/{prediction_id}` is called for a persisted prediction, the result is cached in the `prediction_explanations` table.
