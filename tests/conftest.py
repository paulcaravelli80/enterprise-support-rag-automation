from pathlib import Path

import pytest

from support_rag.embeddings import HashingEmbedder
from support_rag.ingest import ingest_folder
from support_rag.store import InMemoryStore

KB = Path(__file__).resolve().parents[1] / "kb"


@pytest.fixture
def embed():
    return HashingEmbedder()
