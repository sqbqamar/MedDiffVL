"""Clinically aware response-length controller (paper Sec. 3.6, Eq. 7).

Chooses a target generation length ``L*`` from the question type, imaging
modality, and an internal uncertainty estimate:

    L* = L_min(q, m) + lambda * (L_max(q, m) - L_min(q, m)) * sigmoid(beta * u)

The per-bucket bounds below are the defaults referenced by the paper figure
(Fig. 3a); they are configurable. No learned parameters, so the mapping is fully
testable.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Dict, Tuple

# (L_min, L_max) per question-type bucket. Modality can scale these (see below).
DEFAULT_BOUNDS: Dict[str, Tuple[int, int]] = {
    "closed": (16, 48),          # yes/no
    "single_fact": (16, 64),     # one-word
    "short_desc": (48, 128),
    "detailed_desc": (128, 224),
    "counseling": (160, 256),
}

# Optional multiplicative modality adjustment on the *upper* bound.
DEFAULT_MODALITY_SCALE: Dict[str, float] = {
    "cxr": 1.0, "ct": 1.05, "mri": 1.05,
    "histology": 1.1, "gross": 1.1, "ultrasound": 1.0,
}


def _sigmoid(x: float) -> float:
    return 1.0 / (1.0 + math.exp(-x))


@dataclass
class LengthPolicy:
    bounds: Dict[str, Tuple[int, int]] = field(default_factory=lambda: dict(DEFAULT_BOUNDS))
    modality_scale: Dict[str, float] = field(default_factory=lambda: dict(DEFAULT_MODALITY_SCALE))
    beta: float = 4.0
    lam: float = 1.0
    l_cap: int = 256

    def bucket_bounds(self, q: str, m: str | None) -> Tuple[int, int]:
        if q not in self.bounds:
            raise KeyError(f"unknown question type {q!r}; "
                           f"valid: {sorted(self.bounds)}")
        lo, hi = self.bounds[q]
        scale = self.modality_scale.get((m or "").lower(), 1.0)
        hi = min(self.l_cap, int(round(hi * scale)))
        lo = min(lo, hi)
        return lo, hi

    def target_length(self, q: str, m: str | None, u: float) -> int:
        """Return ``L*`` for question type ``q``, modality ``m``, uncertainty ``u``.

        ``u`` is the entropy-based uncertainty estimate; higher ``u`` pushes the
        length toward the upper bound.
        """
        lo, hi = self.bucket_bounds(q, m)
        val = lo + self.lam * (hi - lo) * _sigmoid(self.beta * u)
        return int(round(min(max(val, lo), hi)))

    def round_to_block(self, length: int, block_len: int) -> int:
        """Round ``L*`` up to a multiple of ``block_len`` (sampler requirement)."""
        if block_len <= 0:
            return length
        return int(math.ceil(length / block_len) * block_len)
