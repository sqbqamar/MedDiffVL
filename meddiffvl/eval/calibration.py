"""Calibration metrics.

Implements the binned Expected Calibration Error (ECE) used in the paper, plus a
helper that returns per-bin accuracy/confidence for reliability diagrams.

NOTE on interpretation (mirrors the paper's limitations): when the model is
trained with a loss that directly minimises a binned-ECE surrogate, a low ECE
partly reflects optimising the reported metric. A fair calibration assessment
should also compare against post-hoc calibrators (temperature/Platt scaling) on
a split disjoint from the one used to fit that loss.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import List

import numpy as np


@dataclass
class ReliabilityBins:
    bin_edges: np.ndarray
    bin_acc: np.ndarray
    bin_conf: np.ndarray
    bin_count: np.ndarray


def reliability_bins(confidences, correct, n_bins: int = 10) -> ReliabilityBins:
    """Compute per-bin accuracy, mean confidence, and counts."""
    conf = np.asarray(confidences, dtype=float)
    corr = np.asarray(correct, dtype=float)
    if conf.shape != corr.shape:
        raise ValueError("confidences and correct must have the same shape")
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    acc = np.zeros(n_bins)
    avg_conf = np.zeros(n_bins)
    count = np.zeros(n_bins, dtype=int)
    # bins are (edge_i, edge_{i+1}], with the first bin including 0
    idx = np.clip(np.digitize(conf, edges[1:-1], right=True), 0, n_bins - 1)
    for b in range(n_bins):
        sel = idx == b
        count[b] = int(sel.sum())
        if count[b] > 0:
            acc[b] = corr[sel].mean()
            avg_conf[b] = conf[sel].mean()
    return ReliabilityBins(edges, acc, avg_conf, count)


def expected_calibration_error(confidences, correct, n_bins: int = 10) -> float:
    """Binned ECE = sum_b (n_b / N) * |acc(b) - conf(b)|."""
    rb = reliability_bins(confidences, correct, n_bins=n_bins)
    N = rb.bin_count.sum()
    if N == 0:
        return 0.0
    gaps = np.abs(rb.bin_acc - rb.bin_conf)
    return float(np.sum((rb.bin_count / N) * gaps))
