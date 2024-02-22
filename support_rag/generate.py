from __future__ import annotations

import re

from .store import Hit

ESCALATE = "ESCALATE"

PROMPT = """You are a support assistant. Answer ONLY from the sources below.
Cite every claim as [doc_id]. If the sources do not answer the question,
reply with exactly: {escalate}

Sources:
{sources}

Question: {question}
Answer:"""


def build_prompt(question: str, hits: list[Hit]) -> str:
    sources = "\n".join(f"[{h.chunk.doc_id}] {h.chunk.content}" for h in hits)
    return PROMPT.format(escalate=ESCALATE, sources=sources, question=question)


def cited_doc_ids(answer: str) -> list[str]:
    return list(dict.fromkeys(re.findall(r"\[([\w.-]+)\]", answer)))
