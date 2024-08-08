"""Run the evaluation from the command line.

    python -m support_rag.eval --kb kb --cases support_rag/eval/cases.jsonl

Uses the no-model baseline, so it runs offline. Exit code 1 means the run
missed a threshold, which is what a CI release gate checks.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

from ..embeddings import HashingEmbedder
from ..ingest import ingest_folder
from ..llm import ExtractiveBaseline
from ..store import InMemoryStore
from ..workflow import SupportWorkflow
from .harness import load_cases, run_eval


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="support_rag.eval")
    parser.add_argument("--kb", type=Path, required=True)
    parser.add_argument("--cases", type=Path, required=True)
    parser.add_argument("--k", type=int, default=2, help="chunks passed to the model")
    parser.add_argument("--min-accuracy", type=float, default=0.8)
    parser.add_argument("--min-recall", type=float, default=0.9)
    args = parser.parse_args(argv)

    embed, store = HashingEmbedder(), InMemoryStore()
    stats = ingest_folder(args.kb, store, embed, manifest={})
    report = run_eval(load_cases(args.cases), SupportWorkflow(store, embed, ExtractiveBaseline(), k=args.k))

    print(f"ingested {stats.added} documents, evaluated {report.n} cases")
    print(f"accuracy            {report.accuracy:.2f}")
    print(f"retrieval recall    {report.retrieval_recall:.2f}")
    print(f"escalation accuracy {report.escalation_accuracy:.2f}")
    print(f"outcomes            {report.by_outcome}")
    for question, outcome, reason in report.failures:
        print(f"  FAIL [{outcome}] {question} {('(' + reason + ')') if reason else ''}")
    missed = report.gate(args.min_accuracy, args.min_recall)
    for line in missed:
        print(f"GATE: {line}")
    return 1 if missed else 0


if __name__ == "__main__":
    sys.exit(main())
