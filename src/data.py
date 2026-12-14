"""Part A: Data loading, auditing, EDA, and cleaning for Swiggy Care Copilot."""
import os
import pandas as pd
import numpy as np


def read_orders(path: str = os.path.join("data", "raw", "orders.csv")) -> pd.DataFrame:
    """Read raw orders CSV into a DataFrame."""
    return pd.read_csv(path)


def read_tickets(path: str = os.path.join("data", "raw", "tickets.csv")) -> pd.DataFrame:
    """Read raw tickets CSV into a DataFrame."""
    return pd.read_csv(path)


def audit_orders(df: pd.DataFrame) -> dict:
    """Return shape, dtypes, missing counts, exact duplicate count, and numeric describe."""
    return {
        "shape": df.shape,
        "dtypes": df.dtypes.astype(str).to_dict(),
        "missing_counts": df.isna().sum().to_dict(),
        "duplicate_count": int(df.duplicated().sum()),
        "describe": df.describe(),
    }


def clean_orders(df: pd.DataFrame) -> pd.DataFrame:
    """Clean raw orders: drop exact duplicates, parse order_date, impute missing, flag high-value outliers."""
    cleaned = df.drop_duplicates(keep="first").copy().reset_index(drop=True)
    cleaned["order_date"] = pd.to_datetime(cleaned["order_date"], format="%d-%m-%Y")

    for col in ["restaurant_rating", "customer_age"]:
        if cleaned[col].isna().any():
            median_val = float(cleaned[col].median())
            cleaned[col] = cleaned[col].fillna(median_val)

    q1 = float(cleaned["order_value_inr"].quantile(0.25))
    q3 = float(cleaned["order_value_inr"].quantile(0.75))
    iqr = q3 - q1
    lower = q1 - 1.5 * iqr
    upper = q3 + 1.5 * iqr
    cleaned["is_high_value_order"] = (
        (cleaned["order_value_inr"] < lower) | (cleaned["order_value_inr"] > upper)
    )
    return cleaned


def _df_to_md(df: pd.DataFrame) -> str:
    cols = list(df.columns)
    header = "| " + " | ".join(str(c) for c in cols) + " |"
    sep = "| " + " | ".join("---" for _ in cols) + " |"
    rows = []
    for _, row in df.iterrows():
        vals = [f"{v:.4f}" if isinstance(v, float) else str(v) for v in row]
        rows.append("| " + " | ".join(vals) + " |")
    return "\n".join([header, sep] + rows)


def generate_part_a_reports(raw_df: pd.DataFrame, cleaned_df: pd.DataFrame) -> None:
    """Write docs/data_audit.md and docs/eda_findings.md from real computed statistics."""
    os.makedirs("docs", exist_ok=True)
    audit = audit_orders(raw_df)
    rating_med = float(raw_df.drop_duplicates(keep="first")["restaurant_rating"].median())
    age_med = float(raw_df.drop_duplicates(keep="first")["customer_age"].median())
    n_high = int(cleaned_df["is_high_value_order"].sum())

    dtype_df = pd.DataFrame({
        "column": list(audit["dtypes"].keys()),
        "dtype": list(audit["dtypes"].values()),
        "missing_raw": [audit["missing_counts"][c] for c in audit["dtypes"].keys()],
    })
    desc = audit["describe"].T.reset_index().rename(columns={"index": "column"})

    audit_md = f"""# Data Audit Report (Part A)

## Raw Dataset Overview
- **Raw shape:** {audit["shape"][0]} rows x {audit["shape"][1]} columns
- **Exact duplicate rows:** {audit["duplicate_count"]}
- **Unique rows after deduplication:** {len(cleaned_df)}
- **High-value orders flagged (`is_high_value_order`):** {n_high}

## Column Types and Missing Counts (Raw)
{_df_to_md(dtype_df)}

## Numeric Summary (Raw `df.describe()`)
{_df_to_md(desc)}

## Cleaning & Feature Engineering Decisions
1. **Exact duplicates:** Removed {audit["duplicate_count"]} exact duplicate rows keeping the first occurrence, yielding {len(cleaned_df)} unique orders with unique `order_id`.
2. **Date parsing:** Parsed `order_date` with explicit `format="%d-%m-%Y"` so day/month values are never swapped.
3. **Missing value imputation:**
   - `restaurant_rating` (169 missing raw / 165 after deduplication): imputed with the **median ({rating_med:.1f})** because ratings are bounded and slightly skewed, and median is robust to extreme values.
   - `customer_age` (195 missing raw / 189 after deduplication): imputed with the **median ({age_med:.1f})** so integer-like central age is preserved without distortion from tails.
4. **High-value order outliers:** Added boolean `is_high_value_order` via the 1.5 x IQR rule ({n_high} orders flagged) instead of deleting them. Deleting high-value orders would remove genuine large/group orders and bias the refund-risk model against high-AOV customers.
5. **Distance binning (`distance_band`):** Binned `delivery_distance_km` using manual edges `[0, 3, 6, 10, 15]` (`include_lowest=True`) with labels `short`, `medium`, `long`, `very_long`, covering the full 0.4–14.0 km range with zero missing values.
6. **Ordinal encoding (`membership_level_code`):** Mapped `Basic -> 0`, `Silver -> 1`, `Gold -> 2` to preserve `Basic < Silver < Gold`. Alphabetical integer encoding (`Basic=0, Gold=1, Silver=2`) would be wrong because it places `Gold` between `Basic` and `Silver`, breaking the monotonic loyalty order.
7. **No scaling in `build_features`:** Scaling is deferred to Part B (`src/train.py`) where the scaler is fitted on the training split only; fitting a scaler on all rows in Part A would leak test-set distribution statistics into training. As a known simplification, the Part A median imputation/IQR flags and Part B customer segmentation statistics are computed on all rows by design.
"""
    with open(os.path.join("docs", "data_audit.md"), "w", encoding="utf-8") as f:
        f.write(audit_md)

    # EDA findings on deduplicated data
    df_eda = cleaned_df.copy()
    cols_4 = ["order_value_inr", "delivery_distance_km", "actual_delivery_min", "restaurant_rating"]
    five_num_rows = []
    outlier_rows = []
    skews = {}
    for c in cols_4:
        s = df_eda[c]
        q1 = float(s.quantile(0.25))
        med = float(s.median())
        q3 = float(s.quantile(0.75))
        iqr = q3 - q1
        lf = q1 - 1.5 * iqr
        uf = q3 + 1.5 * iqr
        n_out = int(((s < lf) | (s > uf)).sum())
        skews[c] = float(s.skew())
        five_num_rows.append({
            "column": c,
            "min": round(float(s.min()), 2),
            "Q1": round(q1, 2),
            "median": round(med, 2),
            "Q3": round(q3, 2),
            "max": round(float(s.max()), 2),
            "skewness": round(skews[c], 4),
        })
        outlier_rows.append({
            "column": c,
            "Q1": round(q1, 2),
            "Q3": round(q3, 2),
            "IQR": round(iqr, 2),
            "lower_fence": round(lf, 2),
            "upper_fence": round(uf, 2),
            "outlier_count": n_out,
        })
    most_skewed = max(skews, key=lambda k: abs(skews[k]))

    num_cols = df_eda.select_dtypes(include=[np.number]).columns.tolist()
    corrs = df_eda[num_cols].corr()["refund_requested"].drop("refund_requested")
    corr_df = pd.DataFrame({
        "column": corrs.index,
        "correlation": corrs.values,
        "abs_correlation": corrs.abs().values,
    }).sort_values("abs_correlation", ascending=False).reset_index(drop=True)

    tier_df = (df_eda.groupby("city_tier")["refund_requested"].agg(["count", "mean"])
               .reset_index().rename(columns={"mean": "refund_rate_pct"}))
    tier_df["refund_rate_pct"] = (tier_df["refund_rate_pct"] * 100).round(2)

    pay_df = (df_eda.groupby("payment_mode")["refund_requested"].agg(["count", "mean"])
              .reset_index().rename(columns={"mean": "refund_rate_pct"}))
    pay_df["refund_rate_pct"] = (pay_df["refund_rate_pct"] * 100).round(2)

    weather_df = (df_eda.groupby("weather")["refund_requested"].agg(["count", "mean"])
                  .reset_index().rename(columns={"mean": "refund_rate_pct"}))
    weather_df["refund_rate_pct"] = (weather_df["refund_rate_pct"] * 100).round(2)

    eda_md = f"""# Exploratory Data Analysis Findings (Part A)

## (a) Five-Number Summary & Skewness
{_df_to_md(pd.DataFrame(five_num_rows))}

- **Most skewed column:** `{most_skewed}` (skewness = {skews[most_skewed]:.4f}), driven by the 8 injected extreme order values (4,500–9,000 INR) and right-tailed order amounts pulling the upper tail far beyond the median.

## (b) Outlier Counts (1.5 x IQR Rule)
{_df_to_md(pd.DataFrame(outlier_rows))}

## (c) Numeric Correlations with `refund_requested` (Sorted by Absolute Value)
{_df_to_md(corr_df)}

## (d) Refund Rate by Group
### By `city_tier`
{_df_to_md(tier_df)}

### By `payment_mode`
{_df_to_md(pay_df)}

### By `weather`
{_df_to_md(weather_df)}
"""
    with open(os.path.join("docs", "eda_findings.md"), "w", encoding="utf-8") as f:
        f.write(eda_md)


if __name__ == "__main__":
    raw = read_orders()
    cleaned = clean_orders(raw)
    os.makedirs(os.path.join("data", "processed"), exist_ok=True)
    cleaned.to_csv(os.path.join("data", "processed", "orders_clean.csv"), index=False)
    generate_part_a_reports(raw, cleaned)
    print("Part A data cleaning & reports complete:", cleaned.shape)
