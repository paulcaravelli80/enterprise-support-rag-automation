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

    def delete(self, doc_id: str) -> None:
        self._rows = [(c, v) for c, v in self._rows if c.doc_id != doc_id]

    def search(self, query: Vector, k: int) -> list[Hit]:
        hits = [Hit(c, cosine(query, v)) for c, v in self._rows]
        return sorted(hits, key=lambda h: h.score, reverse=True)[:k]


def schema_sql(dim: int) -> str:
    return f"""
CREATE EXTENSION IF NOT EXISTS vector;
CREATE TABLE IF NOT EXISTS doc_chunks (
    doc_id    text NOT NULL,
    ordinal   int  NOT NULL,
    content   text NOT NULL,
    embedding vector({dim}) NOT NULL,
    PRIMARY KEY (doc_id, ordinal)
);
CREATE INDEX IF NOT EXISTS doc_chunks_embedding_idx
    ON doc_chunks USING hnsw (embedding vector_cosine_ops);
"""
