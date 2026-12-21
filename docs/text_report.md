# Ticket Text Classification Report (Part C)

## 1. Text Cleaning & Stemming vs Lemmatization
- **Chosen technique:** Porter Stemming (`nltk.stem.PorterStemmer`) after lowercasing, regex removal of URLs/mentions/hashtags/order references/punctuation/digits, and English stop-word removal. Stemming suits care-routing well because it is fast, deterministic, and collapses inflectional variants (*refunded/refunding*, *delayed/delaying*) into a shared root without needing POS tagging.
- **Three corpus examples where stemming differs from lemmatization:**
  1. `delivery` -> stem `deliveri` vs lemma `delivery`
  2. `cancelled` -> stem `cancel` vs lemma `cancel` (or `cancelled`)
  3. `freezing` -> stem `freez` vs lemma `freeze`

### Five Original vs Cleaned Tickets
| ticket_text | cleaned |
| --- | --- |
| I was promised a refund but nothing has come back to my account, very disappointed!!! | i was promised a refund but nothing has come back to my account very disappointed |
| GOT PANEER INSTEAD OF CHICKEN, WRONG ITEM DELIVERED, THIS IS URGENT | got paneer instead of chicken wrong item delivered this is urgent |
| CARD WAS CHARGED AND THE APP SAYS PAYMENT PENDING, THIS IS URGENT | card was charged and the app says payment pending this is urgent |
| incomplete order delivered, the raita is absent https://help.example.com/t/6474 | incomplete order delivered the raita is absent |
| order delayed by almost an hour, nobody is updating me, thanks | order delayed by almost an hour nobody is updating me thanks |

## 2. Bag of Words & TF-IDF
- **Vocabulary size:** 170
- **BoW matrix shape:** (900, 170), **Zero cells:** 96.09%
- **TF-IDF matrix shape:** (900, 170), **Zero cells:** 96.09%
- **Manual TF-IDF calculation (ticket index `0`, term `"refund"`):**
  - `TF = 1 / 5 = 0.200000`
  - `IDF = log(900 / 129) = 1.942582`
  - `TF-IDF = 0.388516`
- **Top 5 terms in ticket `0`:** `[('come', 0.7167), ('promis', 0.5627), ('account', 0.5225), ('disappoint', 0.5079), ('refund', 0.3885)]`

## 3. Class Balance
| category | count |
| --- | --- |
| refund_status | 150 |
| wrong_or_missing_item | 150 |
| payment_failure | 150 |
| late_delivery | 150 |
| app_or_account | 150 |
| food_quality | 150 |

## 4. Classifier 1: TF-IDF + Logistic Regression
- **Test Macro-F1:** `0.9500`
| category | precision | recall | f1 |
| --- | --- | --- | --- |
| app_or_account | 0.9032 | 0.9333 | 0.9180 |
| food_quality | 1.0000 | 0.9333 | 0.9655 |
| late_delivery | 0.9355 | 0.9667 | 0.9508 |
| payment_failure | 0.9375 | 1.0000 | 0.9677 |
| refund_status | 1.0000 | 0.9000 | 0.9474 |
| wrong_or_missing_item | 0.9355 | 0.9667 | 0.9508 |

### Confusion Matrix (Classifier 1)
| true \ pred | app_or_account | food_quality | late_delivery | payment_failure | refund_status | wrong_or_missing_item |
| --- | --- | --- | --- | --- | --- | --- |
| app_or_account | 28 | 0 | 1 | 1 | 0 | 0 |
| food_quality | 1 | 28 | 0 | 0 | 0 | 1 |
| late_delivery | 1 | 0 | 29 | 0 | 0 | 0 |
| payment_failure | 0 | 0 | 0 | 30 | 0 | 0 |
| refund_status | 1 | 0 | 0 | 1 | 27 | 1 |
| wrong_or_missing_item | 0 | 0 | 1 | 0 | 0 | 29 |

## 5. Classifier 2: `all-MiniLM-L6-v2` + PyTorch MLP
- **Architecture:** `Linear(384, 128) -> ReLU -> Dropout(0.3) -> Linear(128, 6)`
- **Optimizer & Regularization:** `Adam(lr=0.001, weight_decay=1e-4)` + `Dropout(0.3)` to prevent overfitting on 720 training embeddings.
- **Train Macro-F1:** `1.0000` | **Test Macro-F1:** `0.9779`
- **Overfitting note:** Training loss decreases steadily while train macro-F1 slightly exceeds test macro-F1, showing mild overfitting kept in check by dropout and weight decay.

### Training Loss Every 10 Epochs
| epoch | train_loss |
| --- | --- |
| 10.0000 | 0.1654 |
| 20.0000 | 0.0748 |
| 30.0000 | 0.0475 |
| 40.0000 | 0.0296 |
| 50.0000 | 0.0239 |
| 60.0000 | 0.0208 |
| 70.0000 | 0.0161 |
| 80.0000 | 0.0125 |
| 90.0000 | 0.0113 |
| 100.0000 | 0.0109 |
| 110.0000 | 0.0117 |
| 120.0000 | 0.0114 |

### Per-Class Metrics (Classifier 2)
| category | precision | recall | f1 |
| --- | --- | --- | --- |
| app_or_account | 0.9355 | 0.9667 | 0.9508 |
| food_quality | 1.0000 | 0.9667 | 0.9831 |
| late_delivery | 1.0000 | 0.9667 | 0.9831 |
| payment_failure | 0.9677 | 1.0000 | 0.9836 |
| refund_status | 0.9667 | 0.9667 | 0.9667 |
| wrong_or_missing_item | 1.0000 | 1.0000 | 1.0000 |

### Confusion Matrix (Classifier 2)
| true \ pred | app_or_account | food_quality | late_delivery | payment_failure | refund_status | wrong_or_missing_item |
| --- | --- | --- | --- | --- | --- | --- |
| app_or_account | 29 | 0 | 0 | 1 | 0 | 0 |
| food_quality | 0 | 29 | 0 | 0 | 1 | 0 |
| late_delivery | 1 | 0 | 29 | 0 | 0 | 0 |
| payment_failure | 0 | 0 | 0 | 30 | 0 | 0 |
| refund_status | 1 | 0 | 0 | 0 | 29 | 0 |
| wrong_or_missing_item | 0 | 0 | 0 | 0 | 0 | 30 |

## 6. Comparison, Error Analysis & Routing Choice
| category | tfidf_lr_f1 | minilm_mlp_f1 |
| --- | --- | --- |
| app_or_account | 0.9180 | 0.9508 |
| food_quality | 0.9655 | 0.9831 |
| late_delivery | 0.9508 | 0.9831 |
| payment_failure | 0.9677 | 0.9836 |
| refund_status | 0.9474 | 0.9667 |
| wrong_or_missing_item | 0.9508 | 1.0000 |
| Macro-F1 | 0.9500 | 0.9779 |

- **Routing choice.** We chose TF-IDF with logistic regression for `classify_ticket` in Parts E and F. Its test macro-F1 was 0.9500 compared with 0.9779 for MiniLM + MLP. We accepted the lower score because the classifier can route a ticket without computing a sentence embedding.
- **Test-set selection limitation.** We used the 180-ticket test set to compare classifiers and choose the routing model. Reusing those results for selection can make the reported performance optimistic. For an independent estimate, select the classifier on validation data and evaluate it once on a fresh test set.

### Error Analysis (Distinct Misclassified Test Tickets)
| classifier | ticket_text | true_category | predicted_category | likely_cause |
| --- | --- | --- | --- | --- |
| MiniLM+MLP | cancelled my order last week and the money has not returned, also the app crashes every time I open the cart, thanks order #ORD000755 @support #worstservice | refund_status | app_or_account | The second complaint ("the app crashes every time i open the cart…") suggests app_or_account and may outweigh the first complaint. |
| MiniLM+MLP | The food was cold and tasted stale when it arrived, also i was promised a refund but nothing has come back to my account, this is urgent!!! | food_quality | refund_status | The second complaint ("i was promised a refund but nothing has come…") suggests refund_status and may outweigh the first complaint. |
| MiniLM+MLP | the delivery partner is taking forever and the tracker is stuck, also the promo code field does not load and the screen goes blank | late_delivery | app_or_account | The second complaint ("the promo code field does not load and the…") suggests app_or_account and may outweigh the first complaint. |
| MiniLM+MLP | unable to update my delivery address in the application, also the wallet payment did not go through yet money is gone order #ORD001761 | app_or_account | payment_failure | The second complaint ("the wallet payment did not go through yet money…") suggests payment_failure and may outweigh the first complaint. |
| TF-IDF+LR | Cancelled my order last week and the money has not returned, also they packed the wrong item and forgot the extra side, this is urgent!!! | refund_status | wrong_or_missing_item | The second complaint ("they packed the wrong item and forgot the extra…") suggests wrong_or_missing_item and may outweigh the first complaint. |
| TF-IDF+LR | refund shows processed but I have not received it in my bank, also transaction declined error but balance reduced, thanks | refund_status | payment_failure | The second complaint ("transaction declined error but balance reduced, thanks…") suggests payment_failure and may outweigh the first complaint. |
