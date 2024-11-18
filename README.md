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
