"""Reliability-aware decoding gate (paper Sec. 3.7).

Combines a visual-evidence score ``E`` and an answer-confidence score ``C`` into
a reliability index

    R = alpha * E + (1 - alpha) * C

and maps ``R`` to one of three output modes via two thresholds:

    R >= tau_hi          -> emit the answer as-is
    tau_lo <= R < tau_hi -> attach a hedge phrase
    R <  tau_lo          -> escalate (flag weak image evidence)

Defaults (alpha=0.4, tau_hi=0.78, tau_lo=0.55) follow the paper. The thresholds
should be (re)calibrated on a validation split before deployment.
"""
from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import List


class GateDecision(str, Enum):
    EMIT = "emit"
    HEDGE = "hedge"
    ESCALATE = "escalate"


DEFAULT_HEDGES: List[str] = [
    "Consultation with a radiologist is recommended to confirm these findings.",
    "Please verify this interpretation against the full clinical context.",
]
DEFAULT_ESCALATION = (
    "The image does not appear to contain sufficient evidence to answer reliably; "
    "additional views or clinical information are recommended."
)


@dataclass
class ReliabilityGate:
    alpha: float = 0.4
    tau_hi: float = 0.78
    tau_lo: float = 0.55
    hedges: List[str] = None
    escalation: str = DEFAULT_ESCALATION

    def __post_init__(self):
        if not (0.0 <= self.tau_lo <= self.tau_hi <= 1.0):
            raise ValueError("require 0 <= tau_lo <= tau_hi <= 1")
        if self.hedges is None:
            self.hedges = list(DEFAULT_HEDGES)

    def reliability_index(self, visual_evidence: float, answer_confidence: float) -> float:
        """R = alpha * E + (1 - alpha) * C."""
        return self.alpha * visual_evidence + (1.0 - self.alpha) * answer_confidence

    def decide(self, visual_evidence: float, answer_confidence: float) -> GateDecision:
        R = self.reliability_index(visual_evidence, answer_confidence)
        if R >= self.tau_hi:
            return GateDecision.EMIT
        if R >= self.tau_lo:
            return GateDecision.HEDGE
        return GateDecision.ESCALATE

    def apply(self, answer: str, visual_evidence: float, answer_confidence: float,
              hedge_idx: int = 0) -> str:
        """Return the gated answer text for the given evidence/confidence scores."""
        decision = self.decide(visual_evidence, answer_confidence)
        if decision is GateDecision.EMIT:
            return answer
        if decision is GateDecision.HEDGE:
            hedge = self.hedges[hedge_idx % len(self.hedges)]
            return f"{answer.rstrip()} {hedge}"
        return self.escalation
