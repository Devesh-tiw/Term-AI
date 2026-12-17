"""
Term-AI long-term memory.

ChatGPT-style: quietly learns durable facts about the user from normal
conversation (name, preferences, projects, people, goals) and recalls the
relevant ones in every future session — across restarts, forever, in SQL.

Design:
  * recall_block(query)  → markdown block of relevant memories for the prompt
  * should_extract()     → heuristic: is this exchange worth mining?
  * extract_from_exchange() → LLM mines JSON facts, deduped into SQLite
  * remember_direct()    → instant save for "remember that ..."
"""
from __future__ import annotations

import asyncio
import json
import logging
import re
from difflib import SequenceMatcher
from typing import TYPE_CHECKING

from .db import Database, estimate_tokens
from .persona import EXTRACTION_PROMPT

if TYPE_CHECKING:  # pragma: no cover
    from .llm import OpenRouterClient
    from .config import Config

logger = logging.getLogger(__name__)

# Things that make an exchange obviously memory-worthy
_MEMORY_TRIGGERS = re.compile(
    r"\b(my name(?:'s| is)|i am called|call me|i'm called|"
    r"my (?:friend|wife|husband|mom|mother|dad|father|brother|sister|son|"
    r"daughter|boss|teacher|dog|cat)\b|"
    r"i (?:like|love|hate|prefer|enjoy|use|study|work|live)\b|"
    r"i'?m (?:a|an|working|learning|building|preparing|planning)\b|"
    r"my (?:birthday|job|project|goal|exam|college|company|team|stack)\b|"
    r"remember (?:that|this|:)|don'?t forget(?: that| this|:)?\b|"
    r"for future reference\b)",
    re.IGNORECASE,
)

_IMPORTANCE_BY_CATEGORY = {
    "identity": 1.0,
    "preference": 0.8,
    "person": 0.7,
    "project": 0.75,
    "goal": 0.7,
    "skill": 0.6,
    "fact": 0.5,
}


class MemoryManager:
    def __init__(self, db: Database, cfg: "Config",
                 client: "OpenRouterClient | None" = None):
        self.db = db
        self.cfg = cfg
        self.client = client
        self.exchange_count = 0

    # ------------------------------------------------------------------ recall
    def recall_block(self, query: str) -> str:
        """Memories for the prompt. GLOBAL by design: core identity facts
        (name, top preferences, projects — importance >= 0.85) are ALWAYS
        included in every chat, in every session, even if irrelevant to the
        query. On top of those, the most query-relevant memories are added.
        This is why you never have to re-introduce yourself in a new chat.
        """
        memories = self.db.list_memories(limit=300)
        if not memories:
            return ""
        q_tokens = set(re.findall(r"[a-z0-9]{3,}", query.lower()))

        core, rest = [], []
        for mem in memories:
            (core if mem["importance"] >= 0.85
             or mem["category"] == "identity" else rest).append(mem)

        scored: list[tuple[float, dict]] = []
        for i, mem in enumerate(rest):
            m_tokens = set(re.findall(r"[a-z0-9]{3,}", mem["content"].lower()))
            overlap = len(q_tokens & m_tokens) / max(len(m_tokens), 1) \
                if m_tokens else 0
            recency = 1.0 / (1 + i * 0.02)
            score = (overlap * 3.0) + mem["importance"] * 0.8 + recency * 0.4 \
                + min(mem["recall_count"], 5) * 0.05
            scored.append((score, mem))
        scored.sort(key=lambda pair: pair[0], reverse=True)

        top_core = core[:8]
        top_rest = scored[: max(0, self.cfg.memory_recall_top_k
                                - len(top_core))]
        top = top_core + [mem for _s, mem in top_rest]
        for mem in top:
            if mem["importance"] >= 0.8:
                self.db.touch_memory(mem["id"])
        lines = [f"- ({m['category']}) {m['content']}" for m in top]
        return "\n".join(lines)

    # ----------------------------------------------------------------- triggers
    def should_extract(self, user_text: str) -> bool:
        self.exchange_count += 1
        if len(user_text) < 8:
            return False
        if _MEMORY_TRIGGERS.search(user_text):
            return True
        return self.exchange_count % max(1, int(self.cfg.memory_extract_every)) == 0

    # ---------------------------------------------------------------- extraction
    async def extract_from_exchange(self, user_text: str,
                                    assistant_text: str) -> list[str]:
        """Ask the model to mine durable facts. Returns stored memory strings."""
        if self.client is None:
            return []
        prompt = EXTRACTION_PROMPT.format(
            user=user_text[:4000], assistant=assistant_text[:4000])
        try:
            raw = await asyncio.wait_for(
                self.client.chat(
                    [{"role": "user", "content": prompt}],
                    model=self._cheap_model(),
                    temperature=0.0,
                    max_tokens=300,
                ),
                timeout=30,
            )
        except Exception as e:  # noqa: BLE001 — memory must never break chat
            logger.debug("memory extraction skipped: %s", e)
            return []
        saved = []
        for item in _parse_json_array(raw):
            if not isinstance(item, dict):
                continue
            content = str(item.get("content", "")).strip()
            if not content or len(content) < 4:
                continue
            category = str(item.get("category", "fact")).lower()
            if category not in _IMPORTANCE_BY_CATEGORY:
                category = "fact"
            try:
                importance = float(item.get("importance", 0.5))
            except (TypeError, ValueError):
                importance = 0.5
            importance = max(importance, _IMPORTANCE_BY_CATEGORY[category] * 0.9)
            self.db.add_memory(content, category, min(importance, 1.0))
            saved.append(content)
        return saved

    def _cheap_model(self) -> str:
        model = self.cfg.default_model
        if model:
            return model
        try:
            from .providers import first_model_id
            return first_model_id(getattr(self.cfg, "provider", "openrouter"))                 or "openrouter/free"
        except Exception:  # noqa: BLE001
            return "openrouter/free"

    # ------------------------------------------------------------------ direct
    def remember_direct(self, text: str) -> str:
        """Handle “remember that …” instantly (no LLM round-trip)."""
        cleaned = re.sub(
            r"^\s*(?:please\s+)?remember\s+(?:that|this|:)?\s*",
            "", text, flags=re.IGNORECASE).strip() or text.strip()
        mid = self.db.add_memory(cleaned, "fact", 0.9)
        return f"🧠 Saved to long-term memory #{mid}: “{cleaned}”"


def _parse_json_array(raw: str) -> list:
    """Robustly pull the first JSON array out of an LLM reply."""
    raw = raw.strip()
    raw = re.sub(r"^```(?:json)?\s*|\s*```$", "", raw, flags=re.MULTILINE)
    try:
        data = json.loads(raw)
        if isinstance(data, list):
            return data
    except json.JSONDecodeError:
        pass
    start = raw.find("[")
    end = raw.rfind("]")
    if start != -1 and end > start:
        try:
            data = json.loads(raw[start:end + 1])
            if isinstance(data, list):
                return data
        except json.JSONDecodeError:
            pass
    return []
