from __future__ import annotations

import json
from collections import Counter
from dataclasses import dataclass
from enum import Enum
from pathlib import Path

from ..workflow import Resolution, SupportWorkflow


class Outcome(str, Enum):
    PASS = "pass"
    RETRIEVAL_FAILURE = "retrieval_failure"    # gold doc never reached the model
    GENERATION_ERROR = "generation_error"      # gold doc was there, answer still wrong
    MISSED_ESCALATION = "missed_escalation"    # answered when it should have handed off
    FALSE_ESCALATION = "false_escalation"      # handed off an answerable ticket


@dataclass(frozen=True)
class EvalCase:
    question: str
    gold_doc_id: str | None           # None: nothing covers this, must escalate
    must_contain: tuple[str, ...] = ()


def load_cases(path: Path) -> list[EvalCase]:
    cases = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            row = json.loads(line)
            cases.append(EvalCase(row["question"], row.get("gold_doc_id"), tuple(row.get("must_contain", ()))))
    return cases


def grade(case: EvalCase, res: Resolution) -> Outcome:
    if case.gold_doc_id is None:
        return Outcome.PASS if res.escalated else Outcome.MISSED_ESCALATION
    # Retrieval is checked first, so a retrieval miss is never blamed on the model.
    if case.gold_doc_id not in res.retrieved_doc_ids:
        return Outcome.RETRIEVAL_FAILURE
    if res.escalated:
        return Outcome.FALSE_ESCALATION
    grounded = case.gold_doc_id in res.cited_doc_ids
    correct = all(s.lower() in res.answer.lower() for s in case.must_contain)
    return Outcome.PASS if grounded and correct else Outcome.GENERATION_ERROR


@dataclass(frozen=True)
class Report:
    n: int
    accuracy: float
    retrieval_recall: float
    escalation_accuracy: float
    by_outcome: dict[str, int]
    failures: list[tuple[str, str, str]]  # (question, outcome, escalation reason)

    def gate(self, min_accuracy: float, min_recall: float) -> list[str]:
        """Release gate: the list of thresholds this run missed."""
        missed = []
        if self.accuracy < min_accuracy:
            missed.append(f"accuracy {self.accuracy:.2f} < {min_accuracy:.2f}")
        if self.retrieval_recall < min_recall:
            missed.append(f"retrieval recall {self.retrieval_recall:.2f} < {min_recall:.2f}")
        return missed


def run_eval(cases: list[EvalCase], workflow: SupportWorkflow) -> Report:
    results = [(c, workflow.handle(c.question)) for c in cases]
    outcomes = [grade(c, r) for c, r in results]
    answerable = [o for (c, _), o in zip(results, outcomes) if c.gold_doc_id is not None]
    escalation_ok = sum(r.escalated == (c.gold_doc_id is None) for c, r in results)
    counts = Counter(o.value for o in outcomes)
    return Report(
        n=len(cases),
        accuracy=counts[Outcome.PASS.value] / max(len(cases), 1),
        retrieval_recall=1 - answerable.count(Outcome.RETRIEVAL_FAILURE) / max(len(answerable), 1),
        escalation_accuracy=escalation_ok / max(len(cases), 1),
        by_outcome=dict(counts),
        failures=[(c.question, o.value, r.reason) for (c, r), o in zip(results, outcomes) if o is not Outcome.PASS],
    )
