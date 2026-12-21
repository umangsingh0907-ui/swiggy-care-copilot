"""Part E Task 4: Session memory with conversation buffer, key facts, vector recall, and token guard."""
import re
import numpy as np
from src.text import get_embedder
from src.rag import cosine_sim

MAX_CONTEXT_TOKENS = 150


class Memory:
    """Session memory combining a token-bounded buffer, key-facts dict, and vector recall."""

    def __init__(self):
        self.buffer: list[dict] = []
        self.key_facts: dict = {}
        self.vector_memory: list[dict] = []
        self._turn_counter: int = 0

    def get_fact(self, key: str, default=None):
        """Safely read a key fact using dict.get()."""
        return self.key_facts.get(key, default)

    def _update_key_facts(self, text: str) -> None:
        m_name = re.search(r"\b(?:I am|My name is)\s+([A-Z][a-zA-Z]+)\b", text)
        if m_name:
            self.key_facts["name"] = m_name.group(1)

        m_city = re.search(r"\bfrom\s+([A-Z][a-zA-Z]+)\b", text)
        if m_city:
            self.key_facts["city"] = m_city.group(1)

        m_ord = re.search(r"\b(ORD\d{6})\b", text)
        if m_ord:
            self.key_facts["last_order_id"] = m_ord.group(1)

    def add_user_turn(self, text: str) -> int:
        """Record a user turn in buffer, update key facts, and store its embedding."""
        self._turn_counter += 1
        self.buffer.append({"role": "user", "text": text})
        self._update_key_facts(text)

        vec = get_embedder().encode([text], show_progress_bar=False)[0]
        self.vector_memory.append({
            "turn": self._turn_counter,
            "text": text,
            "vector": np.asarray(vec, dtype=float),
        })
        return self._turn_counter

    def add_ai_turn(self, text: str) -> None:
        """Record an AI response turn in the conversation buffer."""
        self.buffer.append({"role": "AI", "text": text})

    def history_for_prompt(self) -> list[dict]:
        """Return most recent turns fitting within MAX_CONTEXT_TOKENS (whitespace word count)."""
        selected = []
        total_tokens = 0
        for turn in reversed(self.buffer):
            toks = len(turn["text"].split())
            if total_tokens + toks > MAX_CONTEXT_TOKENS:
                break
            selected.append(turn)
            total_tokens += toks
        selected.reverse()
        return selected

    def buffer_stats(self) -> dict:
        """Return token count of current buffer view and whether older turns were dropped."""
        view = self.history_for_prompt()
        view_tokens = sum(len(t["text"].split()) for t in view)
        return {
            "view_turns": len(view),
            "total_turns": len(self.buffer),
            "view_tokens": view_tokens,
            "dropped_older": len(view) < len(self.buffer),
        }

    def recall(self, query: str, k: int = 2, exclude_last: bool = False) -> list[dict]:
        """Return top-k most similar past user turns by cosine similarity."""
        pool = self.vector_memory[:-1] if exclude_last else self.vector_memory
        if not pool:
            return []
        # The current turn is already embedded. Exclude it from candidates.
        if exclude_last and self.vector_memory[-1]["text"] == query:
            q_vec = self.vector_memory[-1]["vector"]
        else:
            q_vec = get_embedder().encode([query], show_progress_bar=False)[0]
        scored = []
        for entry in pool:
            score = cosine_sim(q_vec, entry["vector"])
            scored.append({
                "turn": entry["turn"],
                "text": entry["text"],
                "score": float(score),
            })
        scored.sort(key=lambda x: x["score"], reverse=True)
        return scored[:k]
