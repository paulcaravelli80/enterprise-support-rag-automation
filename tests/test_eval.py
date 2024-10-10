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


def test_escalation_outcomes():
    uncovered = EvalCase("Can I bring my dog?", None)
    assert grade(uncovered, res(escalated=True)) is Outcome.PASS
    assert grade(uncovered, res("Sure [kb-vpn]", retrieved=["kb-vpn"], cited=["kb-vpn"])) is Outcome.MISSED_ESCALATION
    assert grade(CASE, res(escalated=True, retrieved=["kb-vpn"])) is Outcome.FALSE_ESCALATION


def test_report_separates_failure_types_and_gates_the_release(store, embed):
    cases = [
        CASE,
        EvalCase("The printer shows offline", "kb-printer", ("driver",)),
        EvalCase("Can I bring my dog to the office?", None),
    ]
    llm = ScriptedLLM("Renew the certificate [kb-vpn].")  # right for case 1, wrong source for case 2
    report = run_eval(cases, SupportWorkflow(store, embed, llm, k=2))
    assert report.by_outcome == {"pass": 2, "false_escalation": 1}
    assert report.retrieval_recall == 1.0 and report.failures[0][2] == "ungrounded_citation"
    assert report.gate(min_accuracy=0.9, min_recall=0.9) == ["accuracy 0.67 < 0.90"]
    assert report.gate(min_accuracy=0.6, min_recall=0.9) == []


def test_bundled_cases_load():
    cases = load_cases(ROOT / "support_rag" / "eval" / "cases.jsonl")
    assert len(cases) == 7 and sum(c.gold_doc_id is None for c in cases) == 2


def test_cli_exit_code_follows_the_gate(capsys):
    args = ["--kb", str(ROOT / "kb"), "--cases", str(ROOT / "support_rag" / "eval" / "cases.jsonl")]
    assert main(args) == 0
    assert main(args + ["--min-accuracy", "0.99"]) == 1
    assert "GATE: accuracy" in capsys.readouterr().out
