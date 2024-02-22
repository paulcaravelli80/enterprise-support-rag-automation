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


def classify(ticket: str, llm: LLM) -> str:
    """Model first, rules as the safety net. A model reply that is not one of
    the known labels is never passed downstream."""
    try:
        label = llm(PROMPT.format(ticket=ticket)).strip().lower().strip(".")
    except Exception:
        return keyword_category(ticket)
    # Billing keywords win over the model: a missed billing ticket is the
    # expensive mistake, so the rule can only add escalations, never remove them.
    if keyword_category(ticket) == "billing":
        return "billing"
    return label if label in CATEGORIES and label != "other" else keyword_category(ticket)
