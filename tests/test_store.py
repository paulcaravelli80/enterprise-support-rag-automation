from support_rag.chunking import Chunk
from support_rag.store import InMemoryStore, PgVectorStore, schema_sql


def test_upsert_replaces_all_chunks_of_a_document(embed):
    store = InMemoryStore()
    old = [Chunk("d", 0, "vpn certificate"), Chunk("d", 1, "old paragraph about printers")]
    store.upsert("d", old, [embed(c.content) for c in old])
    new = [Chunk("d", 0, "vpn certificate renewal")]
    store.upsert("d", new, [embed(c.content) for c in new])
    assert [h.chunk.content for h in store.search(embed("printers"), k=5)] == ["vpn certificate renewal"]


def test_search_ranks_by_cosine_similarity(store, embed):
    hits = store.search(embed("printer offline driver"), k=2)
    assert hits[0].chunk.doc_id == "kb-printer" and hits[0].score > hits[1].score


class FakeCursor:
    def __init__(self, rows):
        self._rows = rows

    def fetchall(self):
        return self._rows


class FakeConn:
    def __init__(self, rows=()):
        self.rows, self.statements, self.transactions = list(rows), [], 0

    def transaction(self):
        conn = self

        class Tx:
            def __enter__(self):
                conn.transactions += 1

            def __exit__(self, *exc):
                return False

        return Tx()
