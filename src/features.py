"""Part A: Feature engineering for Swiggy Care Copilot."""
import os
import pandas as pd

MEMBERSHIP_MAP = {"Basic": 0, "Silver": 1, "Gold": 2}
DISTANCE_BINS = [0.0, 3.0, 6.0, 10.0, 15.0]
DISTANCE_LABELS = ["short", "medium", "long", "very_long"]

CITY_TIERS = ["Metro", "Tier-2"]
CUISINE_CATEGORIES = ["Biryani", "Chinese", "Desserts", "Fast Food", "North Indian", "South Indian"]
PAYMENT_MODES = ["Card", "Cash on Delivery", "UPI", "Wallet"]
WEATHERS = ["Clear", "Rain"]


def build_features(df: pd.DataFrame) -> pd.DataFrame:
    """Build derived, binned, ordinal, and one-hot features from cleaned orders without scaling."""
    out = pd.DataFrame(index=df.index)
    out["order_id"] = df["order_id"]
    out["customer_id"] = df["customer_id"]

    order_dt = pd.to_datetime(df["order_date"], format="%d-%m-%Y", errors="coerce")
    if order_dt.isna().any():
        order_dt = pd.to_datetime(df["order_date"])

    out["order_month"] = order_dt.dt.month.astype(int)
    out["order_dayofweek"] = order_dt.dt.dayofweek.astype(int)
    out["is_weekend"] = (out["order_dayofweek"] >= 5).astype(int)

    out["order_hour"] = df["order_hour"].astype(int)
    out["items_count"] = df["items_count"].astype(int)
    out["order_value_inr"] = df["order_value_inr"].astype(float)
    out["delivery_distance_km"] = df["delivery_distance_km"].astype(float)
    out["promised_eta_min"] = df["promised_eta_min"].astype(float)
    out["actual_delivery_min"] = df["actual_delivery_min"].astype(float)
    out["restaurant_rating"] = df["restaurant_rating"].astype(float)
    out["customer_age"] = df["customer_age"].astype(float)
    out["customer_tenure_days"] = df["customer_tenure_days"].astype(float)
    out["orders_last_90d"] = df["orders_last_90d"].astype(float)
    out["avg_order_value_inr"] = df["avg_order_value_inr"].astype(float)
    out["is_high_value_order"] = df["is_high_value_order"].astype(int)

    out["delay_min"] = out["actual_delivery_min"] - out["promised_eta_min"]
    out["delay_ratio"] = out["delay_min"] / out["promised_eta_min"]
    out["value_per_item"] = out["order_value_inr"] / out["items_count"]

    out["distance_band"] = pd.cut(
        out["delivery_distance_km"],
        bins=DISTANCE_BINS,
        labels=DISTANCE_LABELS,
        include_lowest=True,
    ).astype(str)

    out["membership_level_code"] = df["membership_level"].map(MEMBERSHIP_MAP).astype(int)

    for tier in CITY_TIERS:
        out[f"city_tier_{tier}"] = (df["city_tier"] == tier).astype(int)
    for cuisine in CUISINE_CATEGORIES:
        out[f"cuisine_category_{cuisine}"] = (df["cuisine_category"] == cuisine).astype(int)
    for mode in PAYMENT_MODES:
        out[f"payment_mode_{mode}"] = (df["payment_mode"] == mode).astype(int)
    for w in WEATHERS:
        out[f"weather_{w}"] = (df["weather"] == w).astype(int)

    if "refund_requested" in df.columns:
        out["refund_requested"] = df["refund_requested"].astype(int)

    return out


if __name__ == "__main__":
    clean_path = os.path.join("data", "processed", "orders_clean.csv")
    df_clean = pd.read_csv(clean_path)
    df_feat = build_features(df_clean)
    out_path = os.path.join("data", "processed", "orders_features.csv")
    df_feat.to_csv(out_path, index=False)
    print("Part A features complete:", df_feat.shape)
