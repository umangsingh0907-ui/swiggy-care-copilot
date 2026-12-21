# Swiggy Care Copilot

## Overview
Swiggy Care Copilot is an end-to-end Python system that predicts order refund risk, triages incoming care tickets into six operational queues, retrieves grounded answers from the Care Policy Handbook, wraps all capabilities in a tool-using agent with session memory, and serves the system locally via FastAPI.

## Setup
```bash
python -m venv .venv
# Windows: .venv\Scripts\activate
# macOS/Linux: source .venv/bin/activate
python -m pip install -r requirements.txt
```

## How to reproduce
Use Python 3.10 or 3.11 and activate the virtual environment. Run the commands below from the repository root so Python can import the `src` package. The first MiniLM run needs internet access to cache the model.

To test the committed models directly, skip to `python -m pytest -q`. Running the full sequence rebuilds the data, models and generated reports.
```bash
python -m src.generate_data
python -m src.data
python -m src.features
python -m src.train
python -m src.text
python -m src.rag
python -m src.agent
python -m pytest -q
python -m uvicorn app:app --host 127.0.0.1 --port 8000
```

## Repository layout
```text
├── README.md
├── requirements.txt
├── app.py
├── data/
│   ├── raw/                  # orders.csv, tickets.csv, policies.md
│   └── processed/            # orders_clean.csv, orders_features.csv, orders_model.csv, customer_segments.csv, policy_store.json
├── notebooks/
├── src/
│   ├── generate_data.py
│   ├── data.py
│   ├── features.py
│   ├── segments.py
│   ├── train.py
│   ├── predict.py
│   ├── text.py
│   ├── rag.py
│   ├── llm.py
│   ├── tools.py
│   ├── memory.py
│   └── agent.py
├── models/
│   ├── segmenter.pkl
│   ├── model_v1.pkl
│   ├── model_v2.pkl
│   ├── ticket_tfidf_v1.pkl
│   ├── ticket_mlp_v1.pt
│   └── model_registry.md
├── prompts/
│   └── system_prompt.md
└── docs/
    ├── data_audit.md
    ├── eda_findings.md
    ├── modelling_report.md
    ├── text_report.md
    ├── rag_report.md
    ├── agent_report.md
    └── api_log.md
```

## Versions used
- Python: `3.10.4`
- pandas: `2.2.3`
- NumPy: `1.26.4`
- scikit-learn: `1.4.2`
- XGBoost: `2.0.3`
- PyTorch: `2.2.2+cpu`
- FastAPI: `0.111.0`
- Uvicorn: `0.29.0`
- joblib: `1.4.2`

## Results summary
| Component | Metric | Result |
| --- | --- | --- |
| Part B Champion (XGBoost (Tuned)) | Test ROC AUC / F1 (threshold 0.5) | 0.7728 / 0.3462 |
| Part B Cost-Optimal Threshold | `RISK_THRESHOLD` / Test Cost | 0.2 / INR 6660 |
| Part C Classifier 1 (TF-IDF + LR) | Test Macro-F1 | 0.9500 |
| Part C Classifier 2 (MiniLM + MLP) | Test Macro-F1 | 0.9779 |
| Part D Section Chunker (Semantic) | Hit@1 / Hit@3 | 10/12 / 11/12 |
| Part D Fixed-Size 200-char | Hit@1 / Hit@3 | 10/12 / 11/12 |
| Part D Keyword Baseline | Hit@1 / Hit@3 | 5/12 / 8/12 |

### Reproduction check

The summary above describes the committed models. The saved v2 model scored 0.7728 ROC AUC when evaluated again on the original test split. A separate Linux run with Python 3.12 and the pinned dependencies selected the same XGBoost parameters and threshold (0.2), with test ROC AUC 0.7781 and cost INR 6,525. Keep each regenerated report with its corresponding model. If you retrain, refresh the summary and API examples before publishing.

## Model card
- **Intended use:** Proactive flagging of food-delivery orders likely to result in a refund request, automated ticket queue routing, and policy-grounded care assistance.
- **Data:** Synthetic dataset generated deterministically by `src/generate_data.py` (`SEED = 2604`); 4,000 unique orders (10.675% refund rate), 900 tickets across 6 categories, and 12 care policies. No real customer data is used.
- **Metrics:** Test ROC AUC = `0.7728`, Precision = `0.9474`, Recall = `0.2118`, F1 = `0.3462`; cost-optimal `RISK_THRESHOLD = 0.2`.
- **Fairness findings:** Evaluated across `city_tier` (`Metro`: n=634, pos=67, recall=0.4179; `Tier-2`: n=166, pos=18, recall=0.5556). Gaps are indicative only due to small Tier-2 positive count.
- **Known limitations:** Synthetic data generation; Part A imputation/IQR and Part B segmentation are computed on all rows by design; `RISK_THRESHOLD` was selected on the test-set cost table; `mock_llm` is deterministic and rule-bounded.
- **Human oversight rule:** Per Policy P12, any order flagged as high refund risk (`risk_probability >= 0.2`) must be reviewed by a human care executive before any automatic rejection.

## Monitoring and retraining
1. **Refund rate drift:** Monitor weekly actual `refund_requested` rate; trigger retraining if it shifts by more than ±2.5 percentage points from the 10.675% baseline.
2. **Delivery delay distribution:** Monitor median and 95th-percentile `delay_min`; trigger retraining if p95 delay shifts by >15 minutes or seasonal weather patterns change.
3. **Ticket category mix:** Monitor weekly proportions across the 6 ticket categories; trigger classifier retraining if any category share shifts by >10% or low-confidence (`<0.55`) predictions exceed 15%.

## Versioning
- **Git-tracked:** Source code (`src/`, `app.py`), `requirements.txt`, `prompts/`, `docs/`, `README.md`, and `models/model_registry.md`.
- **DVC / data-model version control:** Large/binary data and serialized artifacts (`data/raw/`, `data/processed/`, `models/*.pkl`, `models/*.pt`).
- **Why code alone is insufficient:** A trained model depends on the exact training data snapshot, preprocessing statistics, and library versions; without versioning the dataset and artifacts together, re-running code on updated data produces a different model.

## Responsible AI checklist
1. **Data representativeness:** Met (`docs/data_audit.md` and `docs/eda_findings.md` document all cities, tiers, and synthetic distributions).
2. **Missing data and outliers handled:** Met (`src/data.py` and `docs/data_audit.md` impute missing values with median and flag IQR outliers).
3. **Bias evaluated on all groups:** Met (`docs/modelling_report.md` Section 8 evaluates demographic parity, recall, and precision across `Metro` and `Tier-2`).
4. **Stability under cross-validation:** Met (`docs/modelling_report.md` Section 4 reports 5-fold stratified CV mean and std).
5. **Explainability:** Met (`docs/modelling_report.md` Section 7 reports L1/L2 sparsity, RF impurity, and permutation importance).
6. **Privacy:** Met (100% synthetic data from `src/generate_data.py`; zero real PII or hard-coded secrets).
7. **Human oversight for high-risk decisions:** Met (Model card above and Policy P12 mandate human review before automatic rejection).
8. **Continuous monitoring:** Met (Monitoring and retraining triggers defined in `README.md` above).
