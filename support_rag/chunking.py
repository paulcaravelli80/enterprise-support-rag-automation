from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Chunk:
    doc_id: str
    ordinal: int
    content: str


def chunk_document(doc_id: str, text: str, max_words: int = 120, overlap: int = 20) -> list[Chunk]:
    """Fixed-size word windows with overlap, so a fact that straddles a
    boundary still appears whole in one chunk."""
    if overlap >= max_words:
        raise ValueError("overlap must be smaller than max_words")
    words = text.split()
    chunks: list[Chunk] = []
    start = 0
    while start < len(words):
        chunks.append(Chunk(doc_id, len(chunks), " ".join(words[start : start + max_words])))
        if start + max_words >= len(words):
            break
        start += max_words - overlap
    return chunks
