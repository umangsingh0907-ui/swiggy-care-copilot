# Model Registry

| version | file_name | training_data | model_type | key_hyperparameters | test_roc_auc | test_f1 | date |
| --- | --- | --- | --- | --- | --- | --- | --- |
| v1 | models/model_v1.pkl | data/processed/orders_model.csv | LogisticRegression | default (random_state=42) | 0.7912 | 0.3429 | 2026-12-14 |
| v2 | models/model_v2.pkl | data/processed/orders_model.csv | XGBoost (Tuned) | {'subsample': 0.85, 'n_estimators': 200, 'max_depth': 3, 'learning_rate': 0.03, 'colsample_bytree': 0.85} | 0.7728 | 0.3462 | 2026-12-14 |
