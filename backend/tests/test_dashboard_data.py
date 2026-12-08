import pandas as pd

from app.services import data
from app.services.training import _normalize_features


def _session_rows():
    rows = []
    for session_id, (abandoned, weekend, pages, duration, coupon) in enumerate([
        (0, False, 1, 30, False),
        (1, True, 2, 60, True),
        (0, False, 3, 90, False),
        (1, True, 1, 120, True),
    ]):
        row = {column: 0 for column in data.NUMERIC_FEATURES}
        row.update({column: "sample" for column in data.CATEGORICAL_FEATURES})
        row.update({
            "items_in_cart": session_id + 1,
            "cart_value_inr": (session_id + 1) * 100,
            "pages_viewed": pages,
            "session_duration_sec": duration,
            "coupon_used": coupon,
            "is_weekend": weekend,
            "device_type": "mobile" if session_id % 2 else "desktop",
            "product_category": "books" if session_id < 2 else "home",
            "visitor_type": "new" if session_id % 2 else "returning",
            "traffic_source": "organic",
            "payment_method_selected": "card",
            "session_timestamp": pd.Timestamp("2026-01-01", tz="UTC") + pd.Timedelta(days=session_id),
            "cart_abandoned": abandoned,
            "synthetic_nudge_response": "none",
        })
        rows.append(row)
    return pd.DataFrame(rows)


def test_simulator_defaults_and_activity_are_derived_from_dataset(monkeypatch):
    frame = _session_rows()
    monkeypatch.setattr(data, "get_dataset", lambda: frame)

    defaults = data.simulator_defaults()
    charts = data.eda_charts()

    assert defaults["cart_value_inr"] == 250
    assert defaults["items_in_cart"] == 2
    assert defaults["coupon_used"] is False
    assert charts["session_activity"] == {
        "single_page_sessions": 2,
        "single_page_rate": 0.5,
        "average_session_duration_sec": 75.0,
        "average_pages_viewed": 1.75,
    }
    assert {row["name"]: row["sessions"] for row in charts["weekend_analysis"]} == {
        "Weekday": 2,
        "Weekend": 2,
    }
    assert {row["name"]: row["completed_purchases"] for row in charts["weekend_analysis"]} == {
        "Weekday": 2,
        "Weekend": 0,
    }


def test_binary_categorical_values_normalize_consistently():
    rows = []
    for coupon, stock, weekend in ((True, False, True), (1, 0, 1)):
        row = {column: 0 for column in data.NUMERIC_FEATURES}
        row.update({column: "sample" for column in data.CATEGORICAL_FEATURES})
        row.update({"coupon_used": coupon, "stock_available": stock, "is_weekend": weekend})
        rows.append(row)

    normalized = _normalize_features(pd.DataFrame(rows))

    assert normalized.iloc[0].equals(normalized.iloc[1])
