from __future__ import annotations

import hashlib
from dataclasses import dataclass
from pathlib import Path

from .chunking import chunk_document
from .embeddings import Embedder
from .store import VectorStore


@dataclass
class IngestStats:
    added: int = 0
    updated: int = 0
    unchanged: int = 0
    removed: int = 0
