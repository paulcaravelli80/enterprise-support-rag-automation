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


def ingest_folder(folder: Path, store: VectorStore, embed: Embedder, manifest: dict[str, str]) -> IngestStats:
    """Syncs a folder of markdown articles into the store.

    `manifest` maps doc_id to a content hash and is kept between runs, so an
    unchanged article is not embedded again and a deleted article is removed
    from the index instead of being served forever.
    """
    stats = IngestStats()
    seen: set[str] = set()
    for path in sorted(folder.glob("*.md")):
        doc_id = path.stem
        seen.add(doc_id)
        text = path.read_text(encoding="utf-8")
        digest = hashlib.sha256(text.encode()).hexdigest()
        if manifest.get(doc_id) == digest:
            stats.unchanged += 1
            continue
        chunks = chunk_document(doc_id, text)
        store.upsert(doc_id, chunks, [embed(c.content) for c in chunks])
        if doc_id in manifest:
            stats.updated += 1
        else:
            stats.added += 1
        manifest[doc_id] = digest

    for doc_id in set(manifest) - seen:
        store.delete(doc_id)
        del manifest[doc_id]
        stats.removed += 1
    return stats
