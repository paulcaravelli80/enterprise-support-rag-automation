from __future__ import annotations

from dataclasses import dataclass, field

from .classify import HUMAN_ONLY, classify
from .embeddings import Embedder
from .generate import ESCALATE, build_prompt, cited_doc_ids
from .llm import LLM
from .store import VectorStore


@dataclass(frozen=True)
class Resolution:
    category: str
    answer: str
    escalated: bool
    reason: str = ""  # why it went to a human; empty when answered
    retrieved_doc_ids: list[str] = field(default_factory=list)
    cited_doc_ids: list[str] = field(default_factory=list)


class SupportWorkflow:
    """classify -> retrieve -> generate -> validate, with a human hand-off at
    every step that cannot be trusted. The workflow never raises for a ticket;
    a failure becomes an escalation with a reason the operator can read."""

    def __init__(self, store: VectorStore, embed: Embedder, llm: LLM, k: int = 4, min_score: float = 0.25) -> None:
        self._store, self._embed, self._llm, self._k, self._min_score = store, embed, llm, k, min_score

    def handle(self, ticket: str) -> Resolution:
        category = classify(ticket, self._llm)
        if category in HUMAN_ONLY:
            return Resolution(category, "", True, f"policy:{category}")

        try:
            hits = self._store.search(self._embed(ticket), self._k)
        except Exception as exc:
            return Resolution(category, "", True, f"retrieval_error:{type(exc).__name__}")
        retrieved = list(dict.fromkeys(h.chunk.doc_id for h in hits))
        # Weak retrieval: do not let the model improvise an answer.
        if not hits or hits[0].score < self._min_score:
            return Resolution(category, "", True, "weak_retrieval", retrieved)

        try:
            text = self._llm(build_prompt(ticket, hits)).strip()
        except Exception as exc:
            return Resolution(category, "", True, f"llm_error:{type(exc).__name__}", retrieved)

        cited = cited_doc_ids(text)
        if text == ESCALATE:
            return Resolution(category, "", True, "model_declined", retrieved)
        if not cited:
            return Resolution(category, text, True, "no_citation", retrieved)
        if any(c not in retrieved for c in cited):
            return Resolution(category, text, True, "ungrounded_citation", retrieved, cited)
        return Resolution(category, text, False, "", retrieved, cited)
