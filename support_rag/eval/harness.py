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
