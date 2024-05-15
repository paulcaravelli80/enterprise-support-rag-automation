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
