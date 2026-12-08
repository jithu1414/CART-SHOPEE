# Prediction Workflow

## 1. End-to-End Inference Flow

```mermaid
sequenceDiagram
    participant UI as Simulator / DashboardHome (React)
    participant API as FastAPI (/api/simulator/defaults & /api/predict)
    participant ML as training.predict_probability
    participant EXP as explain.explain
    participant DB as SQLite / PostgreSQL

    UI->>API: GET /api/simulator/defaults
    API-->>UI: 23 dataset-derived median/mode features
    Note over UI: User edits 5 fields (cart_value_inr, items_in_cart, product_category, visitor_type, coupon_used)
    UI->>API: POST /api/predict { model, features }
    API->>API: Validate SessionFeatures (Pydantic extra="forbid")
    API->>ML: predict_probability(model_name, features)
    ML->>ML: Verify dataset SHA-256 fingerprint & load bundle + calibrator
    ML->>ML: _normalize_features -> preprocessor.transform (or raw CatBoost frame)
    ML->>ML: Raw predict_proba[:, 1] -> apply Platt/Isotonic calibrator
    ML-->>API: calibrated probability in [1e-6, 1 - 1e-6]
    API->>DB: Insert Prediction (dataset_version="synthetic-cart-v1") + AuditLog
    API-->>UI: PredictionResponse (probability, risk_category, predicted_cart_abandoned, latency)
    UI->>API: POST /api/shap/explain { model, features }
    API->>EXP: TreeSHAP top-10 contributions (XGBoost/CatBoost)
    EXP-->>UI: Ranked local feature contributions
```

## 2. Five-Input Simulator & Context Defaults

Both `DashboardHome.tsx` and `Simulator.tsx` expose 5 interactive inputs:
1. `cart_value_inr` (₹)
2. `items_in_cart`
3. `product_category`
4. `visitor_type`
5. `coupon_used` (`true` / `false`)

The remaining 18 features required by `SessionFeatures` (such as `state`, `city`, `device_type`, `traffic_source`, `discount_percent`, `pages_viewed`, `product_views`, `session_duration_sec`, `time_to_checkout_sec`, `previous_purchases`, `days_since_last_visit`, `payment_method_selected`, `delivery_fee_inr`, `stock_available`, `hour_of_day`, `day_of_week`, `month`, `is_weekend`) are pre-populated from `GET /api/simulator/defaults`, which computes actual medians (numeric) and modes (categorical) from the loaded CSV. No random values are generated or estimated in the browser.

## 3. Probability Calibration & Risk Categorization

1. **Raw Probability:**
   - For `adaboost` and `xgboost`, `_normalize_features(frame)` normalizes categorical strings/binary flags, then `bundle["preprocessor"].transform()` imputes/scales/one-hot-encodes before calling `estimator.predict_proba(...)[:, 1]`.
   - For `catboost`, `_normalize_features(frame)` is passed directly to `CatBoostClassifier.predict_proba(...)[:, 1]`.
2. **Calibration:** `_apply_calibrator()` clips raw probabilities to `[1e-6, 1 - 1e-6]` and applies the stored `isotonic` or `platt` calibrator.
3. **Binary Decision:** `predicted_cart_abandoned = probability >= threshold`, where `threshold` is the model's validation-selected operating threshold from `manifest.json` (e.g., `0.6489` for XGBoost).
4. **Risk Category (`config.py`):**
   - `"low"`: `probability < 0.35` (`ABANDONMENT_LOW_RISK`)
   - `"medium"`: `0.35 <= probability < 0.65`
   - `"high"`: `probability >= 0.65` (`ABANDONMENT_HIGH_RISK`)

## 4. Persistence & Audit Trail

Every successful `POST /api/predict` call writes:
- A `Prediction` row storing `model_name`, `abandonment_probability`, `predicted_cart_abandoned`, `purchase_probability = 1 - probability`, `no_purchase_risk = probability`, `predicted_purchase = not abandoned`, sanitized `input_features`, `inference_latency_ms`, and `dataset_version = "synthetic-cart-v1"`.
- An `AuditLog` entry with `action = "synthetic_cart_prediction"` and `{prediction_id, model, risk_category}`.
