# Dataset Documentation

## 1. Expected Dataset Path & Generation

CartSense AI expects the active dataset at:

```text
backend/data/cartsense_synthetic_cart_sessions_100k.csv
```

- **File Size:** `17,914,362` bytes (~17.08 MB)
- **SHA-256 (current generated file):** `5681f7e219222eb88593120f19100e03938be4b69a75734cadeff90169eacc49`
- **Synthetic Generation Command:**

```powershell
Set-Location backend
.\.venv\Scripts\python.exe -m training.generate_synthetic_dataset
```

The generator (`backend/training/generate_synthetic_dataset.py`) uses `ROW_COUNT = 100_000` and `RANDOM_SEED = 2026` with `numpy.random.default_rng(2026)` to produce a deterministic 30-column CSV. If the file is missing, the backend reports `"status": "dataset_missing"` on `/api/health` and HTTP `503` on dataset-dependent endpoints rather than substituting sample data.

> **Synthetic Data Disclaimer**
> The 100,000-session dataset is **100% synthetic**. All feature distributions, timestamps, abandonment labels, model evaluation metrics, and predictions reflect generated synthetic relationships only and **do not represent real customer behavior or production e-commerce performance**.

> **`synthetic_nudge_response` Disclaimer**
> `synthetic_nudge_response` is generated independently via `rng.choice([0, 1], p=[0.82, 0.18])` as a **demonstration-only outcome**. It is excluded from all model features and **must not be treated as measured marketing campaign evidence or causal nudge uplift**.

## 2. Observed Dataset Summary (100K Synthetic CSV)

Verified via `app.services.data.overview()` and `app.services.data.eda_summary()`:

| Metric | Observed Value |
|---|---|
| Total sessions | `100,000` |
| Columns | `30` |
| Abandoned sessions (`cart_abandoned = 1`) | `63,550` (`63.55%`) |
| Completed purchases (`cart_abandoned = 0`) | `36,450` (`36.45%`) |
| Mean cart value (`cart_value_inr`) | `₹2,731.51` |
| Duplicate rows | `0` |
| Duplicate `session_id` values | `0` |
| Unique `customer_id` values | `19,865` (`80,135` repeated customer session rows) |
| Missing cells | `0` |
| Invalid timestamps | `0` |
| Timestamp window | `2025-01-01T00:00:00+00:00` to `2025-12-14T05:15:00+00:00` (5-min intervals) |

## 3. Target Variable

- **`cart_abandoned`** (`int8`): Binary classification target.
  - `1` = Cart abandoned
  - `0` = Purchase completed
- In `generate_synthetic_dataset.py`, `cart_abandoned` is drawn from a Bernoulli distribution (`rng.binomial(1, sigmoid(risk))`) where `risk` is a synthetic log-odds function of `cart_value_inr`, `discount_percent`, `session_duration_sec`, `items_in_cart > 5`, `device_type == "Mobile"`, `stock_available`, `coupon_used`, `time_to_checkout_sec`, `previous_purchases`, and Gaussian noise `N(0, 0.42)`.

## 4. Complete 30-Column Schema

### A. 23 Model Features (11 Numeric + 12 Categorical)

#### Numeric Features (11)
| Column | Dtype | Unique Values | Generation / Domain Range | Simulator Median Default |
|---|---|---|---|---|
| `items_in_cart` | `int64` | 12 | Clipped Poisson (`1`–`12`) | `3` |
| `cart_value_inr` | `float64` | 91,231 | Clipped Gamma (`99.0`–`50,000.0`) | `2315.045` |
| `discount_percent` | `float64` | 587 | Clipped Normal (`0.0`–`60.0`) | `12.1` |
| `pages_viewed` | `int64` | 21 | Clipped Poisson (`1`–`30`) | `6` |
| `product_views` | `int64` | 24 | Clipped Poisson (`1`–`50`) | `9` |
| `session_duration_sec` | `int64` | 1,454 | Clipped Gamma (`20`–`3,600`) | `281.0` |
| `time_to_checkout_sec` | `int64` | 2,103 | Clipped Gamma (`30`–`4,500`) | `457.0` |
| `previous_purchases` | `int64` | 12 | Clipped Poisson (`0`–`30`) | `2` |
| `days_since_last_visit` | `int64` | 192 | Clipped Gamma (`0`–`365`) | `19.0` |
| `delivery_fee_inr` | `float64` | 5 | `0.0` if `cart_value_inr >= 999`, else `{49, 79, 99, 149}` | `0.0` |
| `hour_of_day` | `int64` | 24 | `0`–`23` derived from `session_timestamp` | `11` |

#### Categorical Features (12)
| Column | Dtype | Unique Values | Categories / Domain | Simulator Mode Default |
|---|---|---|---|---|
| `state` | `str` | 7 | `Maharashtra`, `Karnataka`, `Delhi`, `Tamil Nadu`, `Telangana`, `Gujarat`, `West Bengal` | `Tamil Nadu` |
| `city` | `str` | 8 | `Mumbai`, `Bengaluru`, `Delhi`, `Chennai`, `Hyderabad`, `Ahmedabad`, `Kolkata`, `Pune` | `Delhi` |
| `product_category` | `str` | 7 | `Electronics`, `Fashion`, `Home`, `Beauty`, `Grocery`, `Sports`, `Books` | `Grocery` |
| `device_type` | `str` | 3 | `Mobile`, `Desktop`, `Tablet` | `Tablet` |
| `traffic_source` | `str` | 6 | `Organic Search`, `Paid Search`, `Social`, `Email`, `Direct`, `Referral` | `Paid Search` |
| `visitor_type` | `str` | 3 | `Returning_Visitor` (`58%`), `New_Visitor` (`39%`), `Other` (`3%`) | `Returning_Visitor` |
| `coupon_used` | `int64` (binary cat.) | 2 | `0` (`72%`), `1` (`28%`) — normalized to `"0"` / `"1"` | `false` |
| `payment_method_selected` | `str` | 5 | `UPI`, `Card`, `COD`, `Wallet`, `NetBanking` | `UPI` |
| `stock_available` | `int64` (binary cat.) | 2 | `0` (`8%`), `1` (`92%`) — normalized to `"0"` / `"1"` | `true` |
| `day_of_week` | `str` | 7 | `Monday`–`Sunday` (from timestamp) | `Friday` |
| `month` | `str` | 12 | `Jan`–`Dec` (from timestamp) | `Aug` |
| `is_weekend` | `int64` (binary cat.) | 2 | `0` / `1` (from timestamp) — normalized to `"0"` / `"1"` | `false` |

### B. 7 Excluded Columns (Leakage, Identifiers, Ordering, & Target)

| Column | Dtype | Unique Values | Exclusion Reason |
|---|---|---|---|
| `session_id` | `string` | 100,000 | Unique session identifier (`SES-0000001`…); used only for deduplication and stable sorting |
| `customer_id` | `string` | 19,865 | Customer identifier (`CUST-000001`…); used only to purge overlapping customers across chronological splits |
| `session_timestamp` | `datetime64[us, UTC]` | 100,000 | Temporal ordering key only; excluded from model features |
| `pincode` | `string` | 94,086 | High-cardinality location identifier omitted to reduce privacy and overfitting risk |
| `purchase_completed` | `int64` | 2 | Direct inverse of target (`1 - cart_abandoned`); excluded to prevent target leakage |
| `synthetic_nudge_response` | `int64` | 2 | Demonstration-only synthetic response column (`p=[0.82, 0.18]`); excluded to prevent leakage and non-causal interpretation |
| `cart_abandoned` | `int8` | 2 | Binary target label (`TARGET`) |

## 5. Legacy Dataset Reference (`online_shoppers_intention.csv`)

`backend/data/online_shoppers_intention.csv` (`1,072,063` bytes) and `reports/eda_summary_uci_legacy.json` remain in the repository strictly as historical reference from the earlier UCI purchase-intention version (`12,330` rows, `Revenue` target). The current application does **not** read or score against the UCI file, and artifact fingerprint validation in `available_models()` rejects any non-synthetic artifacts.
