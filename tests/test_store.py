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

    def execute(self, sql, params=()):
        self.statements.append((sql, params))
        return FakeCursor(self.rows)


def test_pgvector_upsert_replaces_inside_one_transaction():
    conn = FakeConn()
    PgVectorStore(conn).upsert("d", [Chunk("d", 0, "a"), Chunk("d", 1, "b")], [[1.0, 0.0], [0.0, 1.0]])
    assert conn.transactions == 1
    assert [sql.split()[0] for sql, _ in conn.statements] == ["DELETE", "INSERT", "INSERT"]
    assert conn.statements[1][1] == ("d", 0, "a", "[1.000000,0.000000]")


def test_pgvector_search_orders_by_distance_and_returns_similarity():
    conn = FakeConn(rows=[("kb-vpn", 0, "renew the certificate", 0.91)])
    hits = PgVectorStore(conn).search([0.5, 0.5], k=3)
    sql, params = conn.statements[0]
    assert "ORDER BY embedding <=> %s::vector LIMIT %s" in sql and "1 - (embedding <=> %s::vector)" in sql
    assert params == ("[0.500000,0.500000]", "[0.500000,0.500000]", 3)
    assert hits[0].chunk.doc_id == "kb-vpn" and hits[0].score == 0.91


def test_schema_uses_the_embedding_dimension():
    assert "vector(1536)" in schema_sql(1536) and "vector_cosine_ops" in schema_sql(1536)
