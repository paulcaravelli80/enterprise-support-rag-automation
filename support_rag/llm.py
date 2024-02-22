from __future__ import annotations

import re
from typing import Callable

# The whole system sees a model as "prompt in, text out". Vendor SDKs are
# wrapped behind this callable at the edge, so the workflow and the tests do
# not depend on any one provider.
LLM = Callable[[str], str]


class ExtractiveBaseline:
    """No-model baseline: answers with the text of the top source and cites it.
    It gives the evaluation a floor to compare a real model against, and lets
    CI exercise ingestion, retrieval and grading without network access."""

    def __call__(self, prompt: str) -> str:
        if "Reply with one word" in prompt:
            return "other"  # classification falls back to the keyword rules
        match = re.search(r"^\[([\w.-]+)\] (.+)$", prompt, flags=re.MULTILINE)
        if not match:
            return "ESCALATE"
        doc_id, content = match.groups()
        return f"{content} [{doc_id}]"
