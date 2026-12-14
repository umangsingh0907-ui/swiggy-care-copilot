# Exploratory Data Analysis Findings (Part A)

## (a) Five-Number Summary & Skewness
| column | min | Q1 | median | Q3 | max | skewness |
| --- | --- | --- | --- | --- | --- | --- |
| order_value_inr | 95.0000 | 245.0000 | 311.0000 | 429.0000 | 8874.0000 | 12.5939 |
| delivery_distance_km | 0.4000 | 2.4000 | 3.7000 | 5.4000 | 14.0000 | 1.0649 |
| actual_delivery_min | 13.0000 | 39.0000 | 49.0000 | 59.0000 | 290.0000 | 2.5992 |
| restaurant_rating | 2.5000 | 3.8000 | 4.1000 | 4.4000 | 5.0000 | -0.1438 |

- **Most skewed column:** `order_value_inr` (skewness = 12.5939), driven by the 8 injected extreme order values (4,500–9,000 INR) and right-tailed order amounts pulling the upper tail far beyond the median.

## (b) Outlier Counts (1.5 x IQR Rule)
| column | Q1 | Q3 | IQR | lower_fence | upper_fence | outlier_count |
| --- | --- | --- | --- | --- | --- | --- |
| order_value_inr | 245.0000 | 429.0000 | 184.0000 | -31.0000 | 705.0000 | 410 |
| delivery_distance_km | 2.4000 | 5.4000 | 3.0000 | -2.1000 | 9.9000 | 105 |
| actual_delivery_min | 39.0000 | 59.0000 | 20.0000 | 9.0000 | 89.0000 | 105 |
| restaurant_rating | 3.8000 | 4.4000 | 0.6000 | 2.9000 | 5.3000 | 23 |

## (c) Numeric Correlations with `refund_requested` (Sorted by Absolute Value)
| column | correlation | abs_correlation |
| --- | --- | --- |
| actual_delivery_min | 0.3323 | 0.3323 |
| restaurant_rating | -0.1200 | 0.1200 |
| order_hour | 0.0784 | 0.0784 |
| items_count | 0.0503 | 0.0503 |
| avg_order_value_inr | 0.0366 | 0.0366 |
| orders_last_90d | -0.0364 | 0.0364 |
| customer_tenure_days | -0.0175 | 0.0175 |
| delivery_distance_km | 0.0161 | 0.0161 |
| promised_eta_min | 0.0143 | 0.0143 |
| customer_age | -0.0072 | 0.0072 |
| order_value_inr | 0.0032 | 0.0032 |

## (d) Refund Rate by Group
### By `city_tier`
| city_tier | count | refund_rate_pct |
| --- | --- | --- |
| Metro | 3183 | 10.0500 |
| Tier-2 | 817 | 13.1000 |

### By `payment_mode`
| payment_mode | count | refund_rate_pct |
| --- | --- | --- |
| Card | 743 | 10.7700 |
| Cash on Delivery | 694 | 12.1000 |
| UPI | 2157 | 10.0600 |
| Wallet | 406 | 11.3300 |

### By `weather`
| weather | count | refund_rate_pct |
| --- | --- | --- |
| Clear | 3230 | 9.7200 |
| Rain | 770 | 14.6800 |
