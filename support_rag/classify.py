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

_KEYWORDS = {
    "billing": ("invoice", "charged", "refund", "payment"),
    "access": ("password", "vpn", "login", "certificate", "locked", "authenticator"),
    "hardware": ("printer", "laptop", "monitor", "keyboard"),
}


def keyword_category(ticket: str) -> str:
    text = ticket.lower()
    for category, words in _KEYWORDS.items():
        if any(w in text for w in words):
            return category
    return "other"
