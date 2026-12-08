# Known Issues & Technical Observations

The items below reflect verified observations from inspecting and testing the existing CartSense AI codebase. Per export guidelines, the original application behavior was preserved without modification.

1. **`reports/eda_summary.json` Is Empty (`0` Bytes) Until Generated**
   - In the source repository, `reports/eda_summary.json` exists as a `0`-byte placeholder file, while `reports/eda_summary_uci_legacy.json` holds the legacy UCI report.
   - **Workaround:** Run `python -m training.generate_eda` from `backend/` to populate `reports/eda_summary.json` from the 100K synthetic CSV, or fetch `GET /api/eda/report` from the running API.

2. **`notebooks/` Directory Contains No Notebooks**
   - `notebooks/` contains only `.gitkeep`. No exploratory `.ipynb` notebooks are currently committed in the repository.

3. **Unused `*_threshold.joblib` Artifacts in `backend/artifacts/`**
   - `backend/artifacts/` contains `adaboost_threshold.joblib`, `xgboost_threshold.joblib`, and `catboost_threshold.joblib` alongside `{name}_validation.joblib` and `{name}_test.joblib`. The current `backend/app/services/training.py` writes and reads `{name}_validation.joblib` and does not use `*_threshold.joblib`.

4. **Default Nudge Parameters Yield Negative Per-TP Margin**
   - Default assumptions (`recovery_rate = 0.10`, `nudge_cost = ₹30`, `recovered_order_margin = ₹80`) produce `₹80 * 0.10 - ₹30 = -₹22` per targeted abandoner. Consequently, `POST /api/nudge/optimize` recommends `threshold = 1.00` (`0` sessions targeted, `₹0` profit) unless `recovery_rate` exceeds the `37.5%` break-even point or cost/margin inputs are adjusted.

5. **Local SHAP Unsupported for AdaBoost & Explains Uncalibrated Margin**
   - `POST /api/shap/explain` returns HTTP `422` for `adaboost` because `AdaBoostClassifier` uses `LogisticRegression` base estimators rather than tree models.
   - For `xgboost`, `TreeSHAP` runs on one-hot encoded `ColumnTransformer` columns (`device_type_mobile`, `coupon_used_0`, etc.) and explains raw ensemble log-odds/margins prior to isotonic probability calibration.

6. **Duplicate / Legacy Dashboard Component (`Dashboard.tsx`)**
   - Both `frontend/src/pages/Dashboard.tsx` and `frontend/src/pages/DashboardHome.tsx` exist in `frontend/src/pages/`. `App.tsx` routes `/` to `DashboardHome`; `Dashboard.tsx` is retained in the codebase but unreferenced by active routes.

7. **Unused ORM Tables (`users`, `shopping_sessions`)**
   - `backend/app/models/records.py` defines `User` and `ShoppingSession`, and `migrate_schema()` creates them, but no authentication or session-ingestion endpoints read or write to them.

8. **`GET /analytics/report` Missing Dataset Error Wrapper**
   - Unlike `GET /api/eda/report` (which wraps calls in `_dataset_call()` to return HTTP `503`/`422` on missing/invalid CSV), the legacy compatibility route `GET /analytics/report` calls `data.*` directly and would raise an unhandled `FileNotFoundError` (HTTP `500`) if the CSV is missing.

9. **Docker Compose Data Mount & Build-Time Frontend Origin**
   - `docker-compose.yml` mounts `./backend/data:/app/data:ro`, so `cartsense_synthetic_cart_sessions_100k.csv` must exist on the host before starting containers.
   - `frontend/Dockerfile` bakes `VITE_API_BASE_URL` at image build time (default `http://localhost:8000`).

10. **No Frontend Automated Unit Test Suite**
    - `frontend/package.json` defines `dev`, `build` (`tsc -b && vite build`), and `preview`, with no Vitest/Jest/Playwright test suite configured.
