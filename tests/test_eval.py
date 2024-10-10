from pathlib import Path

from conftest import ScriptedLLM
from support_rag.eval.__main__ import main
from support_rag.eval.harness import EvalCase, Outcome, grade, load_cases, run_eval
from support_rag.workflow import Resolution, SupportWorkflow

ROOT = Path(__file__).resolve().parents[1]
CASE = EvalCase("My VPN certificate expired", "kb-vpn", ("renew",))


def res(answer="", escalated=False, retrieved=(), cited=()):
    return Resolution("access", answer, escalated, "", list(retrieved), list(cited))
