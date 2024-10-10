from pathlib import Path

import pytest

from support_rag.embeddings import HashingEmbedder
from support_rag.ingest import ingest_folder
from support_rag.store import InMemoryStore

KB = Path(__file__).resolve().parents[1] / "kb"


@pytest.fixture
def embed():
    return HashingEmbedder()


@pytest.fixture
def store(embed):
    s = InMemoryStore()
    ingest_folder(KB, s, embed, manifest={})
    return s


class ScriptedLLM:
    """Classification prompts get `label`; answer prompts get `answer`."""

    def __init__(self, answer, label="access"):
        self.answer, self.label, self.answer_prompts = answer, label, []

    def __call__(self, prompt: str) -> str:
        if "Reply with one word" in prompt:
            return self.label
        self.answer_prompts.append(prompt)
        if isinstance(self.answer, Exception):
            raise self.answer
        return self.answer
