"""Acceptance tests covering Parts A-F."""
import os
import re
import pandas as pd
from fastapi.testclient import TestClient
from src.data import read_orders, read_tickets, clean_orders
from src.features import build_features
from src.predict import load_model, predict_one, predict_batch
from src.text import clean_text, classify_ticket
from src.rag import chunk_by_section, retrieve, cosine_sim
from src.llm import answer
from src.tools import get_order_details, check_delay_compensation
from src.memory import Memory
from src.agent import run_agent
from app import app


def test_part_a_cleaning_and_features():
    raw = read_orders()
    assert raw.shape == (4080, 21)
    cleaned = clean_orders(raw)
    assert len(cleaned) == 4000
    assert cleaned.isna().sum().sum() == 0
    assert cleaned["order_id"].nunique() == 4000
    feat = build_features(cleaned)
    assert feat["distance_band"].isna().sum() == 0
    assert sorted(feat["membership_level_code"].unique().tolist()) == [0, 1, 2]


def test_part_b_models_and_predict_agreement():
    m1 = load_model("v1")
    m2 = load_model("v2")
    assert "model" in m1 and "model" in m2
    clean_df = pd.read_csv(os.path.join("data", "processed", "orders_clean.csv"))
    sub = clean_df.drop(columns=["refund_requested"]).head(20)
    batch = predict_batch(sub, version="v2")
    for i in range(20):
        p_one = predict_one(sub.iloc[i].to_dict(), version="v2")
        assert abs(p_one - float(batch["risk_probability"].iloc[i])) < 1e-9


def test_part_c_text_and_routing():
    tk = read_tickets()
    for txt in tk["ticket_text"]:
        c = clean_text(txt)
        assert not re.search(r"https?://|@|#|\d", c)
    cat, conf = classify_ticket("my order has not arrived and it is late")
    assert cat == "late_delivery"
    assert 0.0 <= conf <= 1.0


def test_part_d_rag_and_refusal():
    chunks = chunk_by_section()
    assert len(chunks) == 12
    res = retrieve("How long does a card refund take?", k=3)
    assert len(res) == 3
    assert res[0]["score"] >= res[1]["score"] >= res[2]["score"]
    assert answer("What is the capital of Australia?") == "No policy found for this question."


def test_part_e_agent_scenarios():
    assert check_delay_compensation("ORD000266")["compensation_inr"] == 100
    assert check_delay_compensation("ORD000009")["compensation_inr"] == 50
    assert check_delay_compensation("ORD000001")["compensation_inr"] == 0
    out_bad = run_agent("Where is ORD00026?", Memory())
    assert all(t["action"] == "none" for t in out_bad["trace"])
    out_missing = run_agent("ORD999999 never reached me", Memory())
    actions = [t["action"] for t in out_missing["trace"] if t["action"] != "none"]
    assert actions == ["get_order_details"]


def test_part_f_api():
    client = TestClient(app)
    r = client.get("/health")
    assert r.status_code == 200
    assert r.json()["status"] == "ok"
    assert client.post("/predict-risk", json={}).status_code == 422
    assert client.post("/triage", json={"ticket_text": ""}).status_code == 422
    assert client.post("/ask", json={"message": "", "session_id": "test"}).status_code == 422


def test_agent_prompt_memory_and_order_priority(monkeypatch):
    from src import agent

    prompts = []
    original = agent.mock_llm

    def capture(prompt):
        prompts.append(prompt)
        return original(prompt)

    monkeypatch.setattr(agent, "mock_llm", capture)
    session = Memory()
    out = run_agent("My name is Aarav from Pune. ORD000266 was late.", session)
    assert [t["action"] for t in out["trace"]][:2] == [
        "get_order_details", "check_delay_compensation"
    ]
    assert "INR 100" in out["answer"]
    # Force the introduction out of the bounded conversation view.
    session.add_ai_turn("filler " * 150)
    out = run_agent("How long does a card refund take?", session)
    assert out["answer"].endswith("[P02]")
    history = prompts[-1].split("History:", 1)[1].split("Query:", 1)[0]
    assert '"name": "Aarav"' in history and '"last_order_id": "ORD000266"' in history
    assert "filler" not in history
    assert "Turn 1: My name is Aarav" in history and "Turn 2:" not in history
    assert session.buffer_stats()["view_tokens"] <= 150
    assert run_agent("What is the capital of Australia?", session)["answer"] == (
        "No policy found for this question."
    )


def test_agent_validation_and_memory():
    for text in ("   ", "Where is ORD12A345?"):
        out = run_agent(text, Memory())
        assert all(t["action"] == "none" for t in out["trace"])
    session = Memory()
    run_agent("Hi, I am Aarav from Pune.", session)
    run_agent("My order ORD000266 was very late.", session)
    answer = run_agent("Will I get any compensation for it?", session)["answer"]
    assert "104 minutes" in answer and "INR 100" in answer
    answer = run_agent("Remind me which order I complained about and what is my name?", session)["answer"]
    assert "Aarav" in answer and "ORD000266" in answer


def test_order_with_policy_question():
    out = run_agent("How long does a card refund take for ORD000266?", Memory())
    actions = [t["action"] for t in out["trace"]]
    assert actions == ["get_order_details", "check_delay_compensation", "predict_refund_risk", "search_policy"]
    assert "5 to 7 business days" in out["answer"] and out["answer"].endswith("[P02]")
    for message in ("Where is ORDABCDEF?", "ORD000266 and ORDABCDEF"):
        result = run_agent(message, Memory())
        assert "invalid" in result["answer"]
        assert all(t["action"] == "none" for t in result["trace"])
    missing = run_agent("Refund timeline for ORD999999?", Memory())
    assert [t["action"] for t in missing["trace"]] == ["get_order_details"]
