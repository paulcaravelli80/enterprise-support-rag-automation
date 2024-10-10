from pathlib import Path

from conftest import ScriptedLLM
from support_rag.eval.__main__ import main
from support_rag.eval.harness import EvalCase, Outcome, grade, load_cases, run_eval
from support_rag.workflow import Resolution, SupportWorkflow

ROOT = Path(__file__).resolve().parents[1]
CASE = EvalCase("My VPN certificate expired", "kb-vpn", ("renew",))


def res(answer="", escalated=False, retrieved=(), cited=()):
    return Resolution("access", answer, escalated, "", list(retrieved), list(cited))


def test_correct_grounded_answer_passes():
    assert grade(CASE, res("Renew it [kb-vpn]", retrieved=["kb-vpn"], cited=["kb-vpn"])) is Outcome.PASS


def test_gold_doc_missing_is_a_retrieval_failure_even_if_the_answer_reads_well():
    outcome = grade(CASE, res("Renew it [kb-password]", retrieved=["kb-password"], cited=["kb-password"]))
    assert outcome is Outcome.RETRIEVAL_FAILURE


def test_gold_doc_present_but_wrong_answer_is_a_generation_error():
    assert grade(CASE, res("Restart it [kb-vpn]", retrieved=["kb-vpn"], cited=["kb-vpn"])) is Outcome.GENERATION_ERROR


def test_right_words_citing_the_wrong_source_is_a_generation_error():
    outcome = grade(CASE, res("Renew it [kb-mfa]", retrieved=["kb-vpn", "kb-mfa"], cited=["kb-mfa"]))
    assert outcome is Outcome.GENERATION_ERROR
