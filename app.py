from typing import Literal
"""Part F: FastAPI application serving refund-risk prediction, ticket triage, and care copilot agent."""
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, ConfigDict, Field
from src.predict import predict_one, RISK_THRESHOLD, load_model
from src.text import classify_ticket
from src.memory import Memory
from src.agent import run_agent

app = FastAPI(title="Swiggy Care Copilot API", version="1.0.0")
SESSIONS: dict[str, Memory] = {}


class OrderRiskRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    order_id: str = Field(..., min_length=1)
    customer_id: str = Field(..., min_length=1)
    order_date: str = Field(..., min_length=1)
    order_hour: int = Field(..., ge=0, le=23)
    city: str = Field(..., min_length=1)
    city_tier: str = Field(..., min_length=1)
    cuisine_category: str = Field(..., min_length=1)
    membership_level: Literal["Basic", "Silver", "Gold"]
    payment_mode: str = Field(..., min_length=1)
    weather: str = Field(..., min_length=1)
    items_count: int = Field(..., ge=1)
    order_value_inr: float = Field(..., gt=0)
    delivery_distance_km: float = Field(..., gt=0)
    promised_eta_min: int = Field(..., gt=0)
    actual_delivery_min: int = Field(..., gt=0)
    restaurant_rating: float = Field(..., ge=1.0, le=5.0)
    customer_age: float = Field(..., ge=18.0, le=100.0)
    customer_tenure_days: int = Field(..., ge=0)
    orders_last_90d: int = Field(..., ge=0)
    avg_order_value_inr: float = Field(..., gt=0)
    is_high_value_order: bool = False


class TriageRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    ticket_text: str = Field(..., min_length=1)


class AskRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    message: str = Field(..., min_length=1)
    session_id: str = Field(..., min_length=1, pattern=r"\S")


@app.get("/health")
def health():
    load_model("v2")
    return {"status": "ok", "model_version": "v2"}


@app.post("/predict-risk")
def predict_risk_endpoint(payload: OrderRiskRequest):
    try:
        prob = predict_one(payload.model_dump(), version="v2")
    except (ValueError, FileNotFoundError) as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    return {
        "order_id": payload.order_id,
        "risk_probability": round(prob, 6),
        "risk_threshold": RISK_THRESHOLD,
        "flag": bool(prob >= RISK_THRESHOLD),
        "is_high_risk": bool(prob >= RISK_THRESHOLD),
    }


@app.post("/triage")
def triage_endpoint(payload: TriageRequest):
    if not payload.ticket_text.strip():
        raise HTTPException(status_code=422, detail="ticket_text must not be empty.")
    category, confidence = classify_ticket(payload.ticket_text)
    return {"category": category, "confidence": round(confidence, 6)}


@app.post("/ask")
def ask_endpoint(payload: AskRequest):
    session = SESSIONS.setdefault(payload.session_id, Memory())
    out = run_agent(payload.message, session)
    return {
        "session_id": payload.session_id,
        "answer": out["answer"],
        "trace": out["trace"],
    }
