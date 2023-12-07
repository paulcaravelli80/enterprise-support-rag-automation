from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Protocol

from .chunking import Chunk
from .embeddings import Vector, cosine


@dataclass(frozen=True)
class Hit:
    chunk: Chunk
    score: float  # cosine similarity, higher is better
