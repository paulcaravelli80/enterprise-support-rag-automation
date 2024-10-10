import pytest

from support_rag.chunking import chunk_document
from support_rag.ingest import ingest_folder
from support_rag.store import InMemoryStore


def test_chunks_overlap_so_boundary_facts_survive():
    chunks = chunk_document("d", " ".join(f"w{i}" for i in range(250)), max_words=100, overlap=20)
    assert [c.ordinal for c in chunks] == [0, 1, 2]
    assert chunks[0].content.split()[-20:] == chunks[1].content.split()[:20]
    assert chunks[-1].content.split()[-1] == "w249"


def test_empty_document_yields_no_chunks():
    assert chunk_document("d", "   ") == []


def test_overlap_must_be_smaller_than_the_window():
    with pytest.raises(ValueError):
        chunk_document("d", "a b c", max_words=10, overlap=10)


def test_ingest_is_incremental(tmp_path, embed):
    (tmp_path / "a.md").write_text("vpn certificate renewal steps")
    (tmp_path / "b.md").write_text("printer driver reinstall steps")
    store, manifest, calls = InMemoryStore(), {}, []
