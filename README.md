# 02 - RAG support assistant

## Purpose

Answers support tickets from a knowledge base, and hands the ticket to a
person whenever the answer cannot be trusted. The second half of the project
is the evaluation harness, which measures the workflow and tells a retrieval
problem apart from a generation problem.

## Resume bullets covered

| Bullet | Where |
|---|---|
| Support workflow: ticket classification, document retrieval, response generation, human escalation | `classify.py`, `workflow.py` |
| RAG pipeline: document ingestion, semantic retrieval, grounded generation | `chunking.py`, `ingest.py`, `store.py`, `generate.py` |
| LLM evaluation cases for accuracy, retrieval relevance and escalation; retrieval failures separated from generation errors | `eval/harness.py`, `eval/cases.jsonl` |
| Failure recovery paths and integration boundaries | `workflow.py` (every failure becomes an escalation with a reason), `llm.py` and `store.py` (interfaces) |

## Layout

```
support_rag/
  chunking.py     word windows with overlap
  embeddings.py   embedder interface and a deterministic offline embedder
  store.py        vector store interface, in-memory store, pgvector store and schema
  ingest.py       folder sync: skips unchanged documents, removes deleted ones
  classify.py     ticket category from the model, with keyword rules as a safety net
  generate.py     grounded prompt and citation parsing
  workflow.py     classify -> retrieve -> generate -> validate, with hand-off reasons
  llm.py          model interface and a no-model baseline
  eval/
    harness.py    grading, report, release gate
    cases.jsonl   evaluation cases
    __main__.py   command line entry point
kb/               four sample knowledge base articles
tests/            27 tests, no network
```

## Design notes

- The model is asked only when retrieval found something relevant. Weak
  retrieval goes straight to a human.
- An answer must cite a source that was actually retrieved. No citation, or a
  citation the model made up, is escalated instead of sent.
- Billing tickets always go to a human. A billing keyword overrides the model's
  label, because a missed billing ticket is the costly mistake.
- Grading checks retrieval first. If the right document never reached the
  model, the case is a retrieval failure, however good the answer reads.
- The evaluation command exits with code 1 when accuracy or recall falls below
  a threshold, so it can gate a release in CI.

## What the bundled evaluation shows

With the offline baseline, 6 of 7 cases pass. The failing case asks about a
"locked account" while the article says "accounts lock". The bag-of-words
embedder does not match those word forms, so retrieval is weak and the ticket
is escalated. That is the kind of finding the harness exists to surface, and a
real embedding model is the fix.

## Limits

- `HashingEmbedder` and `ExtractiveBaseline` are offline stand-ins. A real
  embedding model and a real LLM plug in behind the same two callables.
- `PgVectorStore` is tested against a fake connection (SQL and parameters are
  checked), not a running PostgreSQL.
