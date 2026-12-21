"""Part E Tasks 2-7: Care agent with Perceive-Reason-Act-Observe loop, memory, and evaluation."""
import json
import os
import re
import pandas as pd
from src.text import classify_ticket
from src.tools import get_order_details, check_delay_compensation, predict_refund_risk, search_policy
from src.memory import Memory
from src.llm import build_prompt, mock_llm, MIN_SCORE

WELL_FORMED_ORD = re.compile(r"\b(ORD\d{6})\b")
ANY_ORD_TOKEN = re.compile(r"\b(ORD(?:[A-Z]{6}|(?=[A-Z0-9_-]*[0-9])[A-Z0-9_-]+))\b", re.I)
POLICY_TOPIC = re.compile(
    r"\b(refunds?|cancell?ation|cancel|promo|coupons?|membership|gold|missing|wrong|"
    r"quality|payment|cash|upi|wallet|account|mobile|escalat\w*)\b", re.I
)


def _is_greeting_only(msg: str) -> bool:
    low = msg.lower().strip()
    return any(p in low for p in ["i am ", "my name is "]) and not any(
        w in low for w in ["order", "late", "refund", "policy", "promo", "cancel", "cash", "app", "gold", "number", "?", "ord"]
    )


def _is_key_fact_recall(msg: str) -> bool:
    low = msg.lower()
    return any(p in low for p in ["remind me", "what is my name", "which order i complained", "my name"])


def _is_vector_recall(msg: str) -> bool:
    low = msg.lower()
    return "earlier" in low or "asked before" in low or "what did i ask" in low


def _needs_delay_comp(msg: str, category: str) -> bool:
    low = msg.lower()
    return bool(re.search(r"\b(late|delayed?|delays?|lateness|compensation|compensate|waiting|not arrived|never reached)\b", low))


def run_agent(message: str, session: Memory | None = None) -> dict:
    """Execute Perceive-Reason-Act-Observe loop and return answer, trace, and session."""
    if session is None:
        session = Memory()

    raw = "" if message is None else str(message)
    trace: list[dict] = []

    # Validate empty/whitespace
    if not raw.strip():
        trace.append({
            "thought": "Message is empty or whitespace-only; refuse politely without calling tools.",
            "action": "none",
            "action_input": {},
            "observation": "Empty message rejected.",
        })
        return {
            "answer": "Please enter a message so I can help with your order or policy question.",
            "trace": trace,
            "session": session,
        }

    # Perceive
    any_ord_match = next((m for m in ANY_ORD_TOKEN.finditer(raw)
                          if not WELL_FORMED_ORD.fullmatch(m.group())), None)
    valid_ord_match = WELL_FORMED_ORD.search(raw)
    if any_ord_match:
        bad_id = any_ord_match.group(1)
        trace.append({
            "thought": f"Detected malformed order ID '{bad_id}'; refuse politely without calling any tool.",
            "action": "none",
            "action_input": {"order_id": bad_id},
            "observation": "Malformed order ID rejected.",
        })
        return {
            "answer": f"The order ID '{bad_id}' appears invalid. Please provide an order ID starting with 'ORD' followed by 6 digits (for example, ORD000266).",
            "trace": trace,
            "session": session,
        }

    category, conf = classify_ticket(raw)
    session.add_user_turn(raw)
    recalled = session.recall(raw, k=2, exclude_last=True)
    # Keep memory in History so stale facts cannot replace policy evidence.
    history = "\n".join([
        "Key facts: " + json.dumps(session.key_facts, ensure_ascii=False),
        "Recent conversation:",
        *(f"{t['role']}: {t['text']}" for t in session.history_for_prompt()),
        "Recalled turns:",
        *(f"Turn {t['turn']}: {t['text']}" for t in recalled),
    ])

    # Order-based path (explicit valid ID or remembered ID for lateness/compensation)
    target_oid = valid_ord_match.group(1) if valid_ord_match else (
        session.get_fact("last_order_id") if _needs_delay_comp(raw, category) else None
    )
    if not target_oid and _is_greeting_only(raw):
        name = session.get_fact("name", "there")
        city = session.get_fact("city")
        city_note = f" from {city}" if city else ""
        thought = "User introduced themselves without an order or policy query; store key facts and greet politely."
        greeting = f"Hello {name}{city_note}! How can I help with your order or care policy question today?"
        ans = mock_llm(build_prompt(raw, [{"chunk_id": "MEMORY", "text": greeting}], history=history))
        trace.append({"thought": thought, "action": "none", "action_input": {}, "observation": session.key_facts.copy()})
        session.add_ai_turn(ans)
        return {"answer": ans, "trace": trace, "session": session}

    if not target_oid and _is_key_fact_recall(raw):
        name = session.get_fact("name", "unknown")
        last_ord = session.get_fact("last_order_id", "none")
        city = session.get_fact("city", "unknown")
        fact_text = f"Customer name is {name} (from {city}), and the last order complained about is {last_ord}."
        trace.append({
            "thought": "User asked to recall personal/order facts; read key_facts via .get() and place [MEMORY] first.",
            "action": "memory_key_facts",
            "action_input": {"keys": ["name", "city", "last_order_id"]},
            "observation": fact_text,
        })
        prompt = build_prompt(raw, [{"chunk_id": "MEMORY", "text": fact_text}], history=history)
        ans = mock_llm(prompt)
        session.add_ai_turn(ans)
        return {"answer": ans, "trace": trace, "session": session}

    if not target_oid and _is_vector_recall(raw):
        if recalled:
            top = recalled[0]
            mem_text = (
                f"In turn {top['turn']} (similarity {top['score']:.4f}), you asked: \"{top['text']}\". "
            )
        else:
            mem_text = "No earlier matching turn found in vector memory."
        trace.append({
            "thought": "User asked about an earlier question; query vector memory recall() and place [MEMORY] first.",
            "action": "memory_recall",
            "action_input": {"query": raw, "k": 2},
            "observation": recalled,
        })
        prompt = build_prompt(raw, [{"chunk_id": "MEMORY", "text": mem_text}], history=history)
        ans = mock_llm(prompt)
        session.add_ai_turn(ans)
        return {"answer": ans, "trace": trace, "session": session}

    chunks = []
    if target_oid:
        details = get_order_details(target_oid)
        trace.append({
            "thought": f"Valid order ID '{target_oid}' detected (category={category}); fetch order details first.",
            "action": "get_order_details",
            "action_input": {"order_id": target_oid},
            "observation": details,
        })
        if "error" in details:
            ans = f"Sorry, I could not find order {target_oid}. Please double-check your order ID."
            session.add_ai_turn(ans)
            return {"answer": ans, "trace": trace, "session": session}

        comp = check_delay_compensation(target_oid)
        trace.append({
            "thought": "Check P01 compensation for the confirmed order.",
            "action": "check_delay_compensation",
            "action_input": {"order_id": target_oid},
            "observation": comp,
        })
        risk = predict_refund_risk(target_oid)
        trace.append({
            "thought": "Check refund risk score for proactive care routing.",
            "action": "predict_refund_risk",
            "action_input": {"order_id": target_oid},
            "observation": risk,
        })
        summary = (
            f"Order {comp['order_id']} had a delay of {comp['delay_min']} minutes "
            f"(promised {details['promised_eta_min']} min, actual {details['actual_delivery_min']} min). "
            f"Under policy P01, the late-delivery compensation is INR {comp['compensation_inr']}. "
            f"Refund risk probability is {risk['risk_probability']}."
        )
        chunks.append({"chunk_id": "P01", "text": summary})

    # Keep order observations available, but lead with the requested policy.
    if not target_oid or POLICY_TOPIC.search(raw):
        query = WELL_FORMED_ORD.sub("", raw).strip()
        results = search_policy(query)["results"]
        trace.append({
            "thought": f"Retrieve policy evidence for the customer question ({category}, {conf:.2f}).",
            "action": "search_policy",
            "action_input": {"query": query},
            "observation": [{"chunk_id": r["chunk_id"], "score": round(r["score"], 4)} for r in results],
        })
        chunks = results + chunks if results and results[0]["score"] >= MIN_SCORE else []
    prompt = build_prompt(raw, chunks, history=history)
    ans = mock_llm(prompt)
    session.add_ai_turn(ans)
    return {"answer": ans, "trace": trace, "session": session}


def _df_to_md(df: pd.DataFrame) -> str:
    cols = list(df.columns)
    header = "| " + " | ".join(str(c) for c in cols) + " |"
    sep = "| " + " | ".join("---" for _ in cols) + " |"
    rows = []
    for _, row in df.iterrows():
        vals = [f"{v:.4f}" if isinstance(v, float) else str(v) for v in row]
        rows.append("| " + " | ".join(vals) + " |")
    return "\n".join([header, sep] + rows)


def run_part_e() -> dict:
    """Run validation tests, 12-turn scripted session, and 8 scenarios; write docs/agent_report.md."""
    os.makedirs("docs", exist_ok=True)

    # Task 3: Validation cases
    val_cases = [
        ("Malformed ID", "Where is ORD00026?"),
        ("Empty message", "   "),
        ("Unknown ID", "Order ORD999999 never arrived"),
    ]
    val_rows = []
    for label, msg in val_cases:
        out = run_agent(msg, Memory())
        actions = [t["action"] for t in out["trace"] if t["action"] != "none"]
        val_rows.append({
            "case": label,
            "message": msg,
            "tools_called": ", ".join(actions) if actions else "none",
            "answer": out["answer"],
        })

    # Task 5: 12-turn scripted session
    turns = [
        "Hi, I am Aarav from Pune.",
        "My order ORD000266 was very late.",
        "Will I get any compensation for it?",
        "Also what is the refund timeline for UPI?",
        "Can I use two promo codes next time?",
        "How do I change my registered mobile number?",
        "Do Gold members get free delivery?",
        "The app freezes on the cart page.",
        "What is the cancellation fee after the restaurant accepts?",
        "Is Cash on Delivery allowed for a 2500 rupee order?",
        "Remind me which order I complained about and what is my name?",
        "What did I ask earlier about changing my number?",
    ]
    sess = Memory()
    transcript_rows = []
    for i, msg in enumerate(turns, start=1):
        out = run_agent(msg, sess)
        stats = sess.buffer_stats()
        actions = [t["action"] for t in out["trace"] if t["action"] != "none"]
        recalled_info = ""
        for t in out["trace"]:
            if t["action"] == "memory_recall" and t["observation"]:
                top_r = t["observation"][0]
                recalled_info = f"turn {top_r['turn']} (score={top_r['score']:.4f})"
        transcript_rows.append({
            "turn": i,
            "user_text": msg,
            "answer": out["answer"],
            "tools_called": ", ".join(actions) if actions else "none",
            "buffer_tokens": stats["view_tokens"],
            "older_dropped": stats["dropped_older"],
            "recalled": recalled_info,
        })

    # Task 6: 8 single-message scenarios
    scenarios = [
        (1, "ORD000266 was delivered so late, what do I get?", "delay 104, INR 100, policy P01"),
        (2, "Order ORD000047 arrived late", "delay 58, INR 50, policy P01"),
        (3, "ORD000009 reached after a long wait", "delay 30, INR 50, policy P01"),
        (4, "ORD000001 was a bit late", "delay 29, INR 0"),
        (5, "ORD000002 was fine, just checking the status", "delay 8, INR 0"),
        (6, "ORD999999 never reached me", "only get_order_details called, polite refusal"),
        (7, "Where is ORD00026?", "malformed ID rejected, no tool called"),
        (8, "How long does a card refund take?", "no order ID, search_policy used, policy P02 cited"),
    ]
    scen_rows = []
    for num, msg, exp in scenarios:
        out = run_agent(msg, Memory())
        actions = [t["action"] for t in out["trace"] if t["action"] != "none"]
        comp_amt = "-"
        for t in out["trace"]:
            if t["action"] == "check_delay_compensation" and isinstance(t["observation"], dict):
                comp_amt = f"INR {t['observation'].get('compensation_inr')}"
        if num <= 5:
            expected_delay, expected_amount = [(104,100),(58,50),(30,50),(29,0),(8,0)][num-1]
            matched = comp_amt == f"INR {expected_amount}" and f"delay of {expected_delay} minutes" in out["answer"]
        elif num == 6:
            matched = actions == ["get_order_details"]
        elif num == 7:
            matched = not actions
        else:
            matched = actions == ["search_policy"] and out["answer"].endswith("[P02]")
        scen_rows.append({
            "matches": matched,
            "#": num,
            "message": msg,
            "tools_called": ", ".join(actions) if actions else "none",
            "compensation": comp_amt,
            "expected": exp,
            "answer": out["answer"],
        })

    report_md = f"""# Care Agent Report (Part E)

## 1. Tool Routing Rule Table
| Condition | Action / Tools Called |
| --- | --- |
| Empty/whitespace or malformed order ID | No tool called; polite refusal |
| Valid order ID or remembered ID on a delay or compensation query | Look up the order first. Stop on an error. Otherwise check compensation and refund risk. For a separate policy topic, search without the ID and put the retrieved evidence first. |
| Introduction only | Store the name and city and greet the customer. |
| Personal facts or order recall | Read key facts and put the answer in the first `[MEMORY]` chunk. |
| Earlier question | Put the closest earlier turn in the first `[MEMORY]` chunk. |
| Policy / general care query (no order ID) | `search_policy(query)` -> `mock_llm` with `MIN_SCORE` check |

Each prompt includes key facts, the latest 150 words of complete turns that fit, and up to two similar earlier user turns. The current message cannot recall itself. The transcript identifies the turn quoted in a recall answer.

## 2. Validation & Refusal Cases
{_df_to_md(pd.DataFrame(val_rows))}

## 3. 12-Turn Scripted Session Transcript (`MAX_CONTEXT_TOKENS = 150`)
{_df_to_md(pd.DataFrame(transcript_rows))}

- **Memory supply note:** Turn 3 uses `key_facts['last_order_id']` (`ORD000266`); Turn 11 answers from `key_facts` (`Aarav`, `ORD000266`) after older turns are dropped from the 150-token buffer view; Turn 12 answers from `vector_memory.recall()` matching Turn 6.

## 4. Eight-Scenario Evaluation
{_df_to_md(pd.DataFrame(scen_rows))}

## 5. Single Agent vs Multi-Agent Design
- One agent handles all four tools and keeps a single conversation history.
- The same lookup validates the order before any compensation or risk check.
- A single trace lets a reviewer follow each decision without reconciling separate sessions.
- I would split the work if refund approvals needed separate permissions or policy searches slowed order lookups.
- A triage agent would validate the order and send the category and relevant order facts to a policy agent.
- The policy agent would return the matching policy ID and supporting text.
- A supervisor would receive the order ID, proposed credit, risk flag and citation for human review.
"""
    with open(os.path.join("docs", "agent_report.md"), "w", encoding="utf-8") as f:
        f.write(report_md)

    return {"val_cases": len(val_rows), "turns": len(transcript_rows), "scenarios": len(scen_rows)}


if __name__ == "__main__":
    print("Part E complete:", run_part_e())
