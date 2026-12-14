"""Part E Task 1: Plain Python tools for Swiggy Care Copilot agent."""
import os
import re
import pandas as pd
from src.predict import predict_one, RISK_THRESHOLD
from src.rag import retrieve

CLEAN_ORDERS_PATH = os.path.join("data", "processed", "orders_clean.csv")
ORDER_ID_RE = re.compile(r"^ORD\d{6}$")


def _load_clean_orders() -> pd.DataFrame:
    return pd.read_csv(CLEAN_ORDERS_PATH)


def get_order_details(order_id: str) -> dict:
    """Look up an order in orders_clean.csv and return key delivery, payment, and membership details."""
    oid = str(order_id).strip()
    if not ORDER_ID_RE.match(oid):
        return {"error": f"Malformed order ID '{order_id}'. Expected 'ORD' followed by exactly 6 digits."}
    df = _load_clean_orders()
    sub = df[df["order_id"] == oid]
    if sub.empty:
        return {"error": f"Order '{oid}' was not found."}
    row = sub.iloc[0]
    delay_min = int(row["actual_delivery_min"] - row["promised_eta_min"])
    return {
        "order_id": str(row["order_id"]),
        "city": str(row["city"]),
        "payment_mode": str(row["payment_mode"]),
        "promised_eta_min": int(row["promised_eta_min"]),
        "actual_delivery_min": int(row["actual_delivery_min"]),
        "delay_min": delay_min,
        "order_value_inr": int(row["order_value_inr"]),
        "membership_level": str(row["membership_level"]),
    }


def check_delay_compensation(order_id: str) -> dict:
    """Apply policy P01 to compute late-delivery wallet compensation in INR for an order."""
    details = get_order_details(order_id)
    if "error" in details:
        return details
    delay = details["delay_min"]
    if delay >= 60:
        comp = 100
    elif delay >= 30:
        comp = 50
    else:
        comp = 0
    return {
        "order_id": details["order_id"],
        "delay_min": delay,
        "compensation_inr": comp,
        "policy_id": "P01",
    }


def predict_refund_risk(order_id: str) -> dict:
    """Build features for an order and predict refund probability using models/model_v2.pkl."""
    oid = str(order_id).strip()
    if not ORDER_ID_RE.match(oid):
        return {"error": f"Malformed order ID '{order_id}'. Expected 'ORD' followed by exactly 6 digits."}
    df = _load_clean_orders()
    sub = df[df["order_id"] == oid]
    if sub.empty:
        return {"error": f"Order '{oid}' was not found."}
    order_dict = sub.iloc[0].drop(labels=["refund_requested"], errors="ignore").to_dict()
    prob = predict_one(order_dict, version="v2")
    return {
        "order_id": oid,
        "risk_probability": round(float(prob), 4),
        "risk_threshold": RISK_THRESHOLD,
        "is_high_risk": bool(prob >= RISK_THRESHOLD),
    }


def search_policy(query: str) -> dict:
    """Search the Care Policy Handbook via Part D retrieval and return top-3 matching policies."""
    results = retrieve(query, k=3)
    return {"query": query, "results": results}
