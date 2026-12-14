"""End-to-end runner for Parts A-F: generates data, models, all 7 docs/*.md reports, and README.md."""
import os
import sys
import json
import time
import platform
import subprocess
import numpy as np
import pandas as pd
import sklearn
import xgboost
import torch
import fastapi
import uvicorn
import joblib

from src.data import read_orders, clean_orders, generate_part_a_reports
from src.features import build_features
from src.segments import run_segmentation
from src.train import train_and_evaluate
from src.predict import predict_one, predict_batch
from src.text import run_part_c
from src.rag import run_part_d
from src.agent import run_part_e


def run_part_f_logs(part_b: dict, part_c: dict, part_d: dict) -> None:
    from fastapi.testclient import TestClient
    from app import app

    client = TestClient(app)
    clean_df = pd.read_csv(os.path.join("data", "processed", "orders_clean.csv"))
    sample_row = clean_df.iloc[0].drop(labels=["refund_requested"]).to_dict()
    sample_row["is_high_value_order"] = bool(sample_row["is_high_value_order"])
    sample_row2 = clean_df.iloc[1].drop(labels=["refund_requested"]).to_dict()
    sample_row2["is_high_value_order"] = bool(sample_row2["is_high_value_order"])

    calls = [
        ("POST /predict-risk (valid 1)", "POST", "/predict-risk", sample_row),
        ("POST /predict-risk (valid 2)", "POST", "/predict-risk", sample_row2),
        ("POST /predict-risk (invalid)", "POST", "/predict-risk", {"order_id": "ORD000001"}),
        ("POST /triage (valid 1)", "POST", "/triage", {"ticket_text": "my order has not arrived and it is late"}),
        ("POST /triage (valid 2)", "POST", "/triage", {"ticket_text": "money debited from upi but order not confirmed"}),
        ("POST /triage (invalid)", "POST", "/triage", {"ticket_text": ""}),
        ("POST /ask (valid 1)", "POST", "/ask", {"message": "ORD000266 was delivered so late, what do I get?", "session_id": "demo1"}),
        ("POST /ask (valid 2)", "POST", "/ask", {"message": "How long does a card refund take?", "session_id": "demo1"}),
        ("POST /ask (invalid)", "POST", "/ask", {"message": "", "session_id": "demo1"}),
    ]

    log_blocks = []
    for label, method, path, payload in calls:
        t0 = time.perf_counter()
        resp = client.post(path, json=payload)
        ms = (time.perf_counter() - t0) * 1000.0
        log_blocks.append(
            f"### {label} (`{resp.status_code}`, `{ms:.2f} ms`)\n"
            f"**Request:**\n```json\n{json.dumps(payload, indent=2)}\n```\n"
            f"**Response:**\n```json\n{json.dumps(resp.json(), indent=2)}\n```\n"
        )

    # Batch vs real-time timing
    subset_100 = clean_df.drop(columns=["refund_requested"]).head(100).to_dict(orient="records")
    t0 = time.perf_counter()
    for row in subset_100:
        predict_one(row, version="v2")
    t_100_ms = (time.perf_counter() - t0) * 1000.0
    per_order_one_ms = t_100_ms / 100.0

    t0 = time.perf_counter()
    batch_df = predict_batch(clean_df.drop(columns=["refund_requested"]), output_csv=None, version="v2")
    t_batch_ms = (time.perf_counter() - t0) * 1000.0
    per_order_batch_ms = t_batch_ms / len(clean_df)

    # Verify agreement on 20 orders within 1e-9
    for i in range(20):
        p_one = predict_one(clean_df.drop(columns=["refund_requested"]).iloc[i].to_dict(), version="v2")
        p_bat = float(batch_df["risk_probability"].iloc[i])
        assert abs(p_one - p_bat) < 1e-9, f"Mismatch on row {i}: {p_one} vs {p_bat}"

    api_md = f"""# API Log & Batch vs Real-Time Benchmark (Part F)

## Server Start Command
```bash
uvicorn app:app --host 127.0.0.1 --port 8000
```

## Real Request/Response Logs
{"".join(log_blocks)}

## Batch vs Real-Time Prediction Timing
| Mode | Scope | Total Time (ms) | Per-Order Time (ms) |
| --- | --- | --- | --- |
| `predict_one` (real-time) | 100 orders (average) | {t_100_ms:.2f} | {per_order_one_ms:.4f} |
| `predict_batch` (vectorized) | 4,000 orders (1 batch) | {t_batch_ms:.2f} | {per_order_batch_ms:.4f} |

- **Use-case split:** Use `predict_one` for live, interactive care workflows—such as scoring an order during an active `/ask` chat or when a customer opens a ticket—where sub-50 ms single-order latency is needed. Use `predict_batch` for scheduled, offline jobs—such as a nightly proactive sweep across all active/recent orders to flag high-refund-risk deliveries before customers complain—because vectorizing feature engineering and model inference across thousands of rows cuts per-order overhead dramatically.
"""
    with open(os.path.join("docs", "api_log.md"), "w", encoding="utf-8") as f:
        f.write(api_md)

    # Write complete README.md
    cm = part_b["champ_metrics"]
    fair_df = part_b["fair_df"]
    readme_md = f"""# Swiggy Care Copilot

## Overview
Swiggy Care Copilot is an end-to-end Python system that predicts order refund risk, triages incoming care tickets into six operational queues, retrieves grounded answers from the Care Policy Handbook, wraps all capabilities in a tool-using agent with session memory, and serves the system locally via FastAPI.

## Setup
```bash
python -m venv .venv
# Windows: .venv\\Scripts\\activate
# macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
```

## How to reproduce
Run these commands in order from the repository root:
```bash
python src/generate_data.py
python src/data.py
python src/features.py
python src/train.py
python src/text.py
python src/rag.py
python src/agent.py
pytest -q
uvicorn app:app --host 127.0.0.1 --port 8000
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
- Python: `{platform.python_version()}`
- pandas: `{pd.__version__}`
- NumPy: `{np.__version__}`
- scikit-learn: `{sklearn.__version__}`
- XGBoost: `{xgboost.__version__}`
- PyTorch: `{torch.__version__}`
- FastAPI: `{fastapi.__version__}`
- Uvicorn: `{uvicorn.__version__}`
- joblib: `{joblib.__version__}`

## Results summary
| Component | Metric | Result |
| --- | --- | --- |
| Part B Champion ({part_b['champ_name']}) | Test ROC AUC / F1 (threshold 0.5) | {cm['roc_auc']} / {cm['f1']} |
| Part B Cost-Optimal Threshold | `RISK_THRESHOLD` / Test Cost | {part_b['best_thresh']} / INR {part_b['best_cost']} |
| Part C Classifier 1 (TF-IDF + LR) | Test Macro-F1 | {part_c['macro_f1_tfidf']:.4f} |
| Part C Classifier 2 (MiniLM + MLP) | Test Macro-F1 | {part_c['macro_f1_mlp']:.4f} |
| Part D Section Chunker (Semantic) | Hit@1 / Hit@3 | {part_d['sec_h1']}/12 / {part_d['sec_h3']}/12 |
| Part D Fixed-Size 200-char | Hit@1 / Hit@3 | {part_d['fix_h1']}/12 / {part_d['fix_h3']}/12 |
| Part D Keyword Baseline | Hit@1 / Hit@3 | {part_d['kw_h1']}/12 / {part_d['kw_h3']}/12 |

## Model card
- **Intended use:** Proactive flagging of food-delivery orders likely to result in a refund request, automated ticket queue routing, and policy-grounded care assistance.
- **Data:** Synthetic dataset generated deterministically by `src/generate_data.py` (`SEED = 2604`); 4,000 unique orders (10.675% refund rate), 900 tickets across 6 categories, and 12 care policies. No real customer data is used.
- **Metrics:** Test ROC AUC = `{cm['roc_auc']}`, Precision = `{cm['precision']}`, Recall = `{cm['recall']}`, F1 = `{cm['f1']}`; cost-optimal `RISK_THRESHOLD = {part_b['best_thresh']}`.
- **Fairness findings:** Evaluated across `city_tier` (`Metro`: n={int(fair_df.iloc[0]['n_test'])}, pos={int(fair_df.iloc[0]['n_positives'])}, recall={fair_df.iloc[0]['recall']}; `Tier-2`: n={int(fair_df.iloc[1]['n_test'])}, pos={int(fair_df.iloc[1]['n_positives'])}, recall={fair_df.iloc[1]['recall']}). Gaps are indicative only due to small Tier-2 positive count.
- **Known limitations:** Synthetic data generation; Part A imputation/IQR and Part B segmentation are computed on all rows by design; `RISK_THRESHOLD` was selected on the test-set cost table; `mock_llm` is deterministic and rule-bounded.
- **Human oversight rule:** Per Policy P12, any order flagged as high refund risk (`risk_probability >= {part_b['best_thresh']}`) must be reviewed by a human care executive before any automatic rejection.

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
"""
    with open("README.md", "w", encoding="utf-8") as f:
        f.write(readme_md)


if __name__ == "__main__":
    print("1/6 Generating raw data...")
    subprocess.check_call([sys.executable, os.path.join("src", "generate_data.py")])

    print("2/6 Running Part A...")
    raw_df = read_orders()
    cleaned_df = clean_orders(raw_df)
    os.makedirs(os.path.join("data", "processed"), exist_ok=True)
    cleaned_df.to_csv(os.path.join("data", "processed", "orders_clean.csv"), index=False)
    generate_part_a_reports(raw_df, cleaned_df)
    feat_df = build_features(cleaned_df)
    feat_df.to_csv(os.path.join("data", "processed", "orders_features.csv"), index=False)

    print("3/6 Running Part B...")
    seg_res = run_segmentation()
    part_b_res = train_and_evaluate(seg_res)

    print("4/6 Running Part C...")
    part_c_res = run_part_c()

    print("5/6 Running Part D & E...")
    part_d_res = run_part_d()
    run_part_e()

    print("6/6 Running Part F logs & README...")
    run_part_f_logs(part_b_res, part_c_res, part_d_res)
    print("ALL PARTS A-F COMPLETE!")
