# Data Audit Report (Part A)

## Raw Dataset Overview
- **Raw shape:** 4080 rows x 21 columns
- **Exact duplicate rows:** 80
- **Unique rows after deduplication:** 4000
- **High-value orders flagged (`is_high_value_order`):** 410

## Column Types and Missing Counts (Raw)
| column | dtype | missing_raw |
| --- | --- | --- |
| order_id | object | 0 |
| customer_id | object | 0 |
| order_date | object | 0 |
| order_hour | int64 | 0 |
| city | object | 0 |
| city_tier | object | 0 |
| cuisine_category | object | 0 |
| membership_level | object | 0 |
| payment_mode | object | 0 |
| weather | object | 0 |
| items_count | int64 | 0 |
| order_value_inr | int64 | 0 |
| delivery_distance_km | float64 | 0 |
| promised_eta_min | int64 | 0 |
| actual_delivery_min | int64 | 0 |
| restaurant_rating | float64 | 169 |
| customer_age | float64 | 195 |
| customer_tenure_days | int64 | 0 |
| orders_last_90d | int64 | 0 |
| avg_order_value_inr | int64 | 0 |
| refund_requested | int64 | 0 |

## Numeric Summary (Raw `df.describe()`)
| column | count | mean | std | min | 25% | 50% | 75% | max |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| order_hour | 4080.0000 | 17.2833 | 3.7804 | 10.0000 | 14.0000 | 18.0000 | 20.0000 | 23.0000 |
| items_count | 4080.0000 | 3.5892 | 1.5836 | 1.0000 | 2.0000 | 3.0000 | 5.0000 | 9.0000 |
| order_value_inr | 4080.0000 | 397.3439 | 370.3997 | 95.0000 | 244.7500 | 312.0000 | 430.0000 | 8874.0000 |
| delivery_distance_km | 4080.0000 | 4.1320 | 2.3687 | 0.4000 | 2.4000 | 3.7000 | 5.4000 | 14.0000 |
| promised_eta_min | 4080.0000 | 36.5123 | 9.9172 | 15.0000 | 29.0000 | 35.0000 | 42.0000 | 80.0000 |
| actual_delivery_min | 4080.0000 | 50.9583 | 18.8397 | 13.0000 | 39.0000 | 49.0000 | 59.0000 | 290.0000 |
| restaurant_rating | 3911.0000 | 4.0840 | 0.4919 | 2.5000 | 3.7000 | 4.1000 | 4.4000 | 5.0000 |
| customer_age | 3885.0000 | 40.7977 | 13.8887 | 18.0000 | 28.0000 | 41.0000 | 53.0000 | 65.0000 |
| customer_tenure_days | 4080.0000 | 557.5735 | 293.4215 | 3.0000 | 417.7500 | 588.0000 | 755.0000 | 1309.0000 |
| orders_last_90d | 4080.0000 | 10.9130 | 5.7751 | 1.0000 | 5.0000 | 13.0000 | 15.0000 | 22.0000 |
| avg_order_value_inr | 4080.0000 | 370.7203 | 184.1743 | 156.0000 | 262.0000 | 298.5000 | 355.0000 | 963.0000 |
| refund_requested | 4080.0000 | 0.1069 | 0.3090 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 1.0000 |

## Cleaning & Feature Engineering Decisions
1. **Exact duplicates:** Removed 80 exact duplicate rows keeping the first occurrence, yielding 4000 unique orders with unique `order_id`.
2. **Date parsing:** Parsed `order_date` with explicit `format="%d-%m-%Y"` so day/month values are never swapped.
3. **Missing value imputation:**
   - `restaurant_rating` (169 missing raw / 165 after deduplication): imputed with the **median (4.1)** because ratings are bounded and slightly skewed, and median is robust to extreme values.
   - `customer_age` (195 missing raw / 189 after deduplication): imputed with the **median (41.0)** so integer-like central age is preserved without distortion from tails.
4. **High-value order outliers:** Added boolean `is_high_value_order` via the 1.5 x IQR rule (410 orders flagged) instead of deleting them. Deleting high-value orders would remove genuine large/group orders and bias the refund-risk model against high-AOV customers.
5. **Distance binning (`distance_band`):** Binned `delivery_distance_km` using manual edges `[0, 3, 6, 10, 15]` (`include_lowest=True`) with labels `short`, `medium`, `long`, `very_long`, covering the full 0.4–14.0 km range with zero missing values.
6. **Ordinal encoding (`membership_level_code`):** Mapped `Basic -> 0`, `Silver -> 1`, `Gold -> 2` to preserve `Basic < Silver < Gold`. Alphabetical integer encoding (`Basic=0, Gold=1, Silver=2`) would be wrong because it places `Gold` between `Basic` and `Silver`, breaking the monotonic loyalty order.
7. **No scaling in `build_features`:** Scaling is deferred to Part B (`src/train.py`) where the scaler is fitted on the training split only; fitting a scaler on all rows in Part A would leak test-set distribution statistics into training. As a known simplification, the Part A median imputation/IQR flags and Part B customer segmentation statistics are computed on all rows by design.
