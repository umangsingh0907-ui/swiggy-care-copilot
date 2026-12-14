"""Part D: Prompt builder and deterministic mock LLM."""
import os
import re
from src.rag import retrieve

MIN_SCORE = 0.25


def _update_min_score_in_llm(score: float) -> None:
    path = os.path.join("src", "llm.py")
    if os.path.exists(path):
        with open(path, "r", encoding="utf-8") as f:
            txt = f.read()
        txt = re.sub(r"MIN_SCORE\s*=\s*[0-9.]+", f"MIN_SCORE = {score}", txt)
        with open(path, "w", encoding="utf-8") as f:
            f.write(txt)


def build_prompt(query: str, chunks: list[dict], history: str | list | None = None) -> str:
    """Build structured prompt with Goal, Context, Constraint, Format, and Example sections."""
    if not chunks:
        context_block = "INSUFFICIENT_CONTEXT"
    else:
        lines = []
        for ch in chunks:
            tag = ch.get("chunk_id", "POLICY")
            text = str(ch.get("text", "")).strip()
            lines.append(f"[{tag}] {text}")
        context_block = "\n".join(lines)

    hist_str = ""
    if history:
        if isinstance(history, list):
            hist_str = "\n".join(f"{t.get('role', 'user')}: {t.get('text', '')}" for t in history)
        else:
            hist_str = str(history)

    prompt = f"""Goal:
Answer the customer care question accurately using only the provided Context and conversation history.

Context:
{context_block}

History:
{hist_str if hist_str else "None"}

Query:
{query}

Constraint:
Answer only from the Context, cite the source tag in square brackets, say "No policy found for this question." plainly when Context is insufficient, and keep the answer under 80 words.

Format:
<concise answer> [<SOURCE_TAG>]

Example:
Example 1 (Answered):
Context: [P01] When an order arrives 30 minutes or more after the promised ETA, the customer receives a 50 INR wallet credit.
Query: My order was 35 minutes late.
Answer: Orders delayed by 30 minutes or more receive a 50 INR wallet credit automatically within 24 hours. [P01]

Example 2 (Refused):
Context: INSUFFICIENT_CONTEXT
Query: What is the capital of Australia?
Answer: No policy found for this question."""
    return prompt


def mock_llm(prompt: str) -> str:
    """Deterministic mock LLM that parses Context and builds an <80-word grounded answer."""
    m = re.search(r"Context:\s*\n(.*?)\n\s*\nHistory:", prompt, flags=re.DOTALL)
    if not m:
        m = re.search(r"Context:\s*\n(.*?)\n\s*\n(?:Query|Constraint):", prompt, flags=re.DOTALL)
    context_raw = m.group(1).strip() if m else ""

    if not context_raw or "INSUFFICIENT_CONTEXT" in context_raw:
        return "No policy found for this question."

    # Parse chunks in Context
    lines = [ln.strip() for ln in context_raw.splitlines() if ln.strip()]
    first_line = lines[0]
    tag_match = re.match(r"^\[([^\]]+)\]\s*(.*)$", first_line)
    if tag_match:
        tag = tag_match.group(1).strip()
        body = tag_match.group(2).strip()
    else:
        tag = "P01"
        body = first_line

    # Clean markdown heading prefix if present (e.g. "## P01 - Late Delivery Compensation")
    body = re.sub(r"^##\s*P\d{2}\s*-\s*[^\n]+\n*", "", body).strip()
    # Collapse whitespace
    body = re.sub(r"\s+", " ", body).strip()

    # Keep under 75 words so with [TAG] it stays strictly under 80 words
    words = body.split()
    if len(words) > 70:
        body = " ".join(words[:70]).rstrip(".,;:") + "."

    return f"{body} [{tag}]"


def answer(query: str, min_score: float = MIN_SCORE) -> str:
    """Retrieve top policy chunks, check MIN_SCORE, build prompt, and call mock_llm."""
    results = retrieve(query, k=3)
    if not results or results[0]["score"] < min_score:
        prompt = build_prompt(query, [])
    else:
        prompt = build_prompt(query, results)
    return mock_llm(prompt)
