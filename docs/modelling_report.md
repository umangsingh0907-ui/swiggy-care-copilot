# Modelling Report (Part B)

## 1. Customer Segmentation (K-Means, K=2..6)
- **Customer count:** 1048

| K | inertia | silhouette_score |
| --- | --- | --- |
| 2.0000 | 1473.6300 | 0.5337 |
| 3.0000 | 465.9100 | 0.7000 |
| 4.0000 | 362.4500 | 0.5825 |
| 5.0000 | 305.2300 | 0.5777 |
| 6.0000 | 260.3500 | 0.4919 |

- **Chosen K:** `K = 3` because inertia drops sharply from K=2 to K=3 before flattening (elbow), and K=3 yields a strong silhouette separation aligned with the three underlying customer archetypes (frequent regulars, high-AOV occasionals, and newer low-frequency customers).

### Segment Profile Table
| segment | n_customers | orders_last_90d | avg_order_value_inr | customer_tenure_days | order_refund_rate_pct |
| --- | --- | --- | --- | --- | --- |
| Frequent_Regulars | 412 | 14.0000 | 278.5800 | 704.5700 | 9.9000 |
| High_AOV_Occasionals | 270 | 5.1200 | 740.0000 | 510.9900 | 12.7800 |
| New_Low_Frequency | 366 | 2.2200 | 325.9500 | 60.9900 | 11.4100 |

## 2. Stratified Train/Test Split
| split | total | class_0 | class_1 | refund_rate_pct |
| --- | --- | --- | --- | --- |
| Train (80%) | 3200 | 2858 | 342 | 10.6880 |
| Test (20%) | 800 | 715 | 85 | 10.6250 |

## 3. Baseline & Logistic Regression
- **Always-predict-no-refund accuracy (test set):** 0.8938 (89.38%). Accuracy is a poor metric here because with only 10.675% positive refund orders, a trivial model predicting zero refunds achieves nearly 90% accuracy while catching zero actual refund requests.

### Logistic Regression Confusion Matrix (Test Set, threshold=0.5)
| actual | Pred 0 | Pred 1 |
| --- | --- | --- |
| Actual 0 | 713 | 2 |
| Actual 1 | 67 | 18 |

## 4. Model Comparison & 5-Fold Stratified Cross-Validation
| model | precision | recall | f1 | test_roc_auc | cv_roc_auc_mean | cv_roc_auc_std | train_roc_auc | overfit_gap |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| LogisticRegression | 0.9000 | 0.2118 | 0.3429 | 0.7912 | 0.7624 | 0.0248 | 0.7892 | 0.0269 |
| RandomForest | 0.9412 | 0.1882 | 0.3137 | 0.7141 | 0.7402 | 0.0191 | 1.0000 | 0.2598 |
| XGBoost | 0.6800 | 0.2000 | 0.3091 | 0.7083 | 0.7174 | 0.0155 | 1.0000 | 0.2826 |

- **Overfitting note:** Logistic Regression shows near-zero train-vs-CV gap (minimal overfitting), whereas untuned Random Forest and XGBoost show larger positive train-vs-CV gaps, indicating memorisation of training noise before regularization/depth tuning.

## 5. Hyperparameter Tuning (5-Fold Stratified CV, `scoring="roc_auc"`)
- **Metric justification:** `roc_auc` evaluates ranking quality across all probability thresholds without being distorted by the 89:11 class imbalance.
| model | combinations_evaluated | best_cv_roc_auc | test_precision | test_recall | test_f1 | test_roc_auc | best_params |
| --- | --- | --- | --- | --- | --- | --- | --- |
| RandomForest (GridSearchCV) | 27 | 0.7629 | 1.0000 | 0.1765 | 0.3000 | 0.7813 | {'max_depth': 5, 'min_samples_leaf': 5, 'n_estimators': 300} |
| XGBoost (RandomizedSearchCV) | 15 | 0.7692 | 0.9474 | 0.2118 | 0.3462 | 0.7728 | {'subsample': 0.85, 'n_estimators': 200, 'max_depth': 3, 'learning_rate': 0.03, 'colsample_bytree': 0.85} |

- **Champion selected by CV `roc_auc`:** **XGBoost (Tuned)** (chosen strictly from 5-fold CV score, not test metrics).

### Test confusion matrices at threshold 0.5

Each row shows the four counts for 800 test orders. A positive prediction means a refund request.

| Model | TN | FP | FN | TP |
| --- | --- | --- | --- | --- |
| LogisticRegression | 713 | 2 | 67 | 18 |
| RandomForest | 714 | 1 | 69 | 16 |
| XGBoost | 707 | 8 | 68 | 17 |
| RandomForest (tuned) | 715 | 0 | 70 | 15 |
| XGBoost (tuned) | 714 | 1 | 67 | 18 |

## 6. Decision Threshold & Cost Analysis (Test Set)
*Limitation: This threshold-cost selection is performed on the test set as specified; in production a separate validation fold should be used.*
| threshold | TN | FP | FN | TP | precision | recall | f1 | total_cost_inr |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 0.2000 | 647.0000 | 68.0000 | 47.0000 | 38.0000 | 0.3585 | 0.4471 | 0.3979 | 6660.0000 |
| 0.3000 | 692.0000 | 23.0000 | 56.0000 | 29.0000 | 0.5577 | 0.3412 | 0.4234 | 7065.0000 |
| 0.4000 | 705.0000 | 10.0000 | 63.0000 | 22.0000 | 0.6875 | 0.2588 | 0.3761 | 7710.0000 |
| 0.5000 | 714.0000 | 1.0000 | 67.0000 | 18.0000 | 0.9474 | 0.2118 | 0.3462 | 8055.0000 |

- **Cheapest threshold (`RISK_THRESHOLD`):** `0.2` with total test-set cost **INR 6660**.

## 7. Regularization & Feature Interpretation
- **L2 vs L1 (`solver="liblinear"`, `C=1.0`):** L2 zero coefficients = **0**; L1 zero coefficients = **11**.
- **Features removed by L1:** `['delivery_distance_km', 'promised_eta_min', 'actual_delivery_min', 'delay_ratio', 'value_per_item', 'cuisine_category_North Indian', 'payment_mode_Wallet', 'weather_Rain', 'distance_band_medium', 'segment_Frequent_Regulars', 'segment_High_AOV_Occasionals']`
- **Random Forest OOB score:** `0.9044`

### Top 10 Features (Impurity vs Test Permutation Importance, `scoring="roc_auc"`)
| feature | impurity_importance | permutation_roc_auc_drop |
| --- | --- | --- |
| delay_ratio | 0.1086 | 0.0254 |
| delay_min | 0.1047 | 0.0278 |
| actual_delivery_min | 0.0823 | 0.0029 |
| order_value_inr | 0.0553 | -0.0049 |
| value_per_item | 0.0533 | -0.0123 |
| avg_order_value_inr | 0.0527 | -0.0049 |
| restaurant_rating | 0.0515 | 0.0124 |
| delivery_distance_km | 0.0515 | -0.0091 |
| customer_tenure_days | 0.0504 | -0.0053 |
| promised_eta_min | 0.0467 | -0.0125 |

- **Business sense:** Delivery delay (`delay_min`, `delay_ratio`) and `restaurant_rating` dominate top importance, which directly reflects customer refund behaviour when orders arrive late or from lower-rated kitchens. Features with near-zero or negative permutation ROC AUC drop carry little real out-of-sample signal compared to impurity rankings.

## 8. Fairness Check (`city_tier` at `RISK_THRESHOLD=0.2`)
| city_tier | n_test | n_positives | predicted_risky_rate | recall | precision |
| --- | --- | --- | --- | --- | --- |
| Metro | 634 | 67 | 0.1151 | 0.4179 | 0.3836 |
| Tier-2 | 166 | 18 | 0.1988 | 0.5556 | 0.3030 |

- **Absolute gaps:** Demographic parity gap = `0.0837`, Recall gap = `0.1377`, Precision gap = `0.0806`.
- **Interpretation & mitigation:** Treat these gaps as indicative only because `Tier-2` has a small positive count (`18` positive test orders). If a gap exceeds operational tolerance (e.g. >0.05 recall gap), apply group-specific threshold calibration or re-weight training samples by `city_tier`.
