from pathlib import Path

import numpy as np
import pandas as pd


ROW_COUNT = 100_000
RANDOM_SEED = 2026


def generate_dataset() -> pd.DataFrame:
    rng = np.random.default_rng(RANDOM_SEED)

    states = ["Maharashtra", "Karnataka", "Delhi", "Tamil Nadu", "Telangana", "Gujarat", "West Bengal"]
    cities = ["Mumbai", "Bengaluru", "Delhi", "Chennai", "Hyderabad", "Ahmedabad", "Kolkata", "Pune"]
    categories = ["Electronics", "Fashion", "Home", "Beauty", "Grocery", "Sports", "Books"]
    devices = ["Mobile", "Desktop", "Tablet"]
    traffic_sources = ["Organic Search", "Paid Search", "Social", "Email", "Direct", "Referral"]
    visitor_types = ["Returning_Visitor", "New_Visitor", "Other"]
    payment_methods = ["UPI", "Card", "COD", "Wallet", "NetBanking"]
    weekdays = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
    months = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]

    customer_count = 20_000
    train_end = int(ROW_COUNT * 0.70)
    validation_end = int(ROW_COUNT * 0.85)
    validation_size = validation_end - train_end
    partition_ends = [
        0,
        train_end,
        train_end + validation_size // 3,
        train_end + (validation_size * 2) // 3,
        validation_end,
        ROW_COUNT,
    ]
    customer_shares = [0.70, 0.05, 0.05, 0.05, 0.15]
    customer_counts = [int(customer_count * share) for share in customer_shares[:-1]]
    customer_counts.append(customer_count - sum(customer_counts))
    customer_ids = np.empty(ROW_COUNT, dtype=int)
    next_customer_id = 1
    for start, end, count in zip(partition_ends, partition_ends[1:], customer_counts):
        customer_ids[start:end] = rng.integers(
            next_customer_id, next_customer_id + count, size=end - start
        )
        next_customer_id += count

    timestamps = pd.date_range("2025-01-01", periods=ROW_COUNT, freq="5min", tz="UTC")
    cart_values = np.clip(rng.gamma(2.1, 1300, size=ROW_COUNT), 99, 50_000).round(2)
    discount = np.clip(rng.normal(12, 14, size=ROW_COUNT), 0, 60).round(1)
    items = np.clip(rng.poisson(2.5, size=ROW_COUNT) + 1, 1, 12)
    pages = np.clip(rng.poisson(5.5, size=ROW_COUNT) + 1, 1, 30)
    product_views = np.clip(rng.poisson(8.5, size=ROW_COUNT) + 1, 1, 50)
    duration = np.clip(rng.gamma(2.2, 150, size=ROW_COUNT), 20, 3_600).round().astype(int)
    checkout_time = np.clip(rng.gamma(2.4, 220, size=ROW_COUNT), 30, 4_500).round().astype(int)
    previous_purchases = np.clip(rng.poisson(2.2, size=ROW_COUNT), 0, 30)
    days_since_visit = np.clip(rng.gamma(1.4, 18, size=ROW_COUNT), 0, 365).round().astype(int)
    delivery_fee = np.where(cart_values >= 999, 0, rng.choice([49, 79, 99, 149], size=ROW_COUNT)).astype(float)

    coupon_used = rng.choice([0, 1], size=ROW_COUNT, p=[0.72, 0.28])
    stock_available = rng.choice([0, 1], size=ROW_COUNT, p=[0.08, 0.92])
    weekend = (timestamps.day_of_week >= 5).astype(int)
    hour = timestamps.hour
    device = rng.choice(devices, size=ROW_COUNT)
    category = rng.choice(categories, size=ROW_COUNT)

    risk = (
        -0.000006 * cart_values
        + 0.012 * discount
        + 0.0007 * duration
        + 0.035 * (items > 5)
        + 0.20 * (device == "Mobile")
        + 0.18 * (1 - stock_available)
        + 0.10 * (1 - coupon_used)
        + 0.00025 * checkout_time
        - 0.035 * previous_purchases
        + rng.normal(0, 0.42, size=ROW_COUNT)
    )
    probability = 1 / (1 + np.exp(-risk))
    abandoned = rng.binomial(1, probability)

    return pd.DataFrame({
        "session_id": [f"SES-{index:07d}" for index in range(1, ROW_COUNT + 1)],
        "customer_id": [f"CUST-{value:06d}" for value in customer_ids],
        "session_timestamp": timestamps.strftime("%Y-%m-%dT%H:%M:%SZ"),
        "state": rng.choice(states, size=ROW_COUNT),
        "city": rng.choice(cities, size=ROW_COUNT),
        "pincode": rng.integers(100000, 900000, size=ROW_COUNT).astype(str),
        "product_category": category,
        "device_type": device,
        "traffic_source": rng.choice(traffic_sources, size=ROW_COUNT),
        "visitor_type": rng.choice(visitor_types, size=ROW_COUNT, p=[0.58, 0.39, 0.03]),
        "items_in_cart": items,
        "cart_value_inr": cart_values,
        "discount_percent": discount,
        "coupon_used": coupon_used,
        "pages_viewed": pages,
        "product_views": product_views,
        "session_duration_sec": duration,
        "time_to_checkout_sec": checkout_time,
        "previous_purchases": previous_purchases,
        "days_since_last_visit": days_since_visit,
        "payment_method_selected": rng.choice(payment_methods, size=ROW_COUNT),
        "delivery_fee_inr": delivery_fee,
        "stock_available": stock_available,
        "hour_of_day": hour,
        "day_of_week": [weekdays[value] for value in timestamps.day_of_week],
        "month": [months[value] for value in timestamps.month - 1],
        "is_weekend": weekend,
        "purchase_completed": 1 - abandoned,
        "synthetic_nudge_response": rng.choice([0, 1], size=ROW_COUNT, p=[0.82, 0.18]),
        "cart_abandoned": abandoned,
    })


def main() -> None:
    output = Path(__file__).resolve().parents[1] / "data" / "cartsense_synthetic_cart_sessions_100k.csv"
    output.parent.mkdir(parents=True, exist_ok=True)
    generate_dataset().to_csv(output, index=False)
    print(output)


if __name__ == "__main__":
    main()
