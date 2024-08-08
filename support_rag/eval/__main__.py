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
