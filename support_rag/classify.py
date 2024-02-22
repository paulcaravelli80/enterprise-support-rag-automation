from __future__ import annotations

from .llm import LLM

CATEGORIES = ("access", "hardware", "billing", "other")

# Categories that always go to a person, whatever the model could answer.
HUMAN_ONLY = frozenset({"billing"})

PROMPT = """Classify the support ticket into exactly one category:
access, hardware, billing, other.
Reply with one word.

Ticket: {ticket}
Category:"""
