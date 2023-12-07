from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Protocol

from .chunking import Chunk
from .embeddings import Vector, cosine


@dataclass(frozen=True)
class Hit:
    chunk: Chunk
    score: float  # cosine similarity, higher is better


class VectorStore(Protocol):
    def upsert(self, doc_id: str, chunks: list[Chunk], vectors: list[Vector]) -> None: ...
    def delete(self, doc_id: str) -> None: ...
    def search(self, query: Vector, k: int) -> list[Hit]: ...


class InMemoryStore:
    def __init__(self) -> None:
        self._rows: list[tuple[Chunk, Vector]] = []

    def upsert(self, doc_id: str, chunks: list[Chunk], vectors: list[Vector]) -> None:
        self.delete(doc_id)  # replace, so a shortened document leaves no stale chunks
        self._rows.extend(zip(chunks, vectors))
