from fastapi.testclient import TestClient
from app import app
from src.agent import run_agent
from src.memory import Memory
from src.llm import answer

def test_card_text():
    result = answer("How long does a card refund take?")
    assert "5 to 7 business days" in result and result.endswith("[P02]")

def test_gold_after_order():
    session = Memory()
    result = run_agent("ORD000002 was fine, just checking the status", session)
    assert "INR 0" in result["answer"]
    reply = run_agent("Do Gold members get free delivery?", session)["answer"]
    assert "199" in reply and "[P11]" in reply

def test_no_history():
    reply = run_agent("What did I ask earlier?", Memory())["answer"]
    assert "No earlier" in reply

def test_session_required():
    assert TestClient(app).post("/ask", json={"message":"Hi"}).status_code == 422
