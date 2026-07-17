"""Remasking strategies for reverse diffusion sampling.

Two strategies are provided:

* :func:`low_confidence_remask` - the standard MaskGIT rule used as a baseline:
  keep the ``n_keep_masked`` lowest-confidence candidate positions masked.

* :func:`adaptive_remask` - the paper's contribution (Sec. 3.5). It combines a
  time-dependent confidence threshold with a short look-back stability check, so
  that tokens which are both low-confidence *and* not yet stable are prioritised
  for further refinement, while the total masked fraction still matches the
  ``s/t`` requirement of the reverse process (Eq. 2).

All functions operate on plain tensors and contain no learned parameters, so the
selection logic is fully unit-testable.
"""
from __future__ import annotations

from typing import Sequence

import torch

# Defaults from the paper: tau(1) = 0.65, tau(0) = 0.30  ->  tau0 = 0.35, tau1 = 0.30
TAU0_DEFAULT = 0.35
TAU1_DEFAULT = 0.30
GAMMA_DEFAULT = 0.7
LOOKBACK_K_DEFAULT = 3


def time_threshold(t: float, tau0: float = TAU0_DEFAULT, tau1: float = TAU1_DEFAULT) -> float:
    """Time-dependent remasking threshold tau(t) = tau0 * t + tau1 (Eq. 5)."""
    return tau0 * float(t) + tau1


def stability_score(
    history: Sequence[torch.Tensor],
    current_pred: torch.Tensor,
    K: int = LOOKBACK_K_DEFAULT,
) -> torch.Tensor:
    """Fraction of the last ``K`` steps whose argmax token matches the current one.

    Args:
        history: list of past per-position predicted token-id tensors, shape
            ``(L,)`` each, most-recent **last**.
        current_pred: ``(L,)`` current predicted token ids.
        K: look-back window size.

    Returns:
        ``(L,)`` float tensor in [0, 1]. ``1.0`` means the prediction has not
        changed across the available window (fully stable).
    """
    L = current_pred.shape[0]
    if not history:
        return torch.zeros(L, dtype=torch.float32, device=current_pred.device)
    window = list(history)[-K:]
    agree = torch.zeros(L, dtype=torch.float32, device=current_pred.device)
    for past in window:
        agree += (past == current_pred).to(agree.dtype)
    return agree / float(K)


def _topk_lowest(values: torch.Tensor, k: int) -> torch.Tensor:
    """Indices of the ``k`` smallest entries of a 1-D tensor (k may be 0)."""
    if k <= 0:
        return torch.empty(0, dtype=torch.long, device=values.device)
    k = min(k, values.numel())
    return torch.topk(values, k, largest=False).indices


def low_confidence_remask(
    confidences: torch.Tensor,
    candidate_mask: torch.Tensor,
    n_keep_masked: int,
) -> torch.Tensor:
    """MaskGIT baseline: keep the ``n_keep_masked`` least-confident candidates masked.

    Args:
        confidences: ``(L,)`` per-position confidence (max softmax prob).
        candidate_mask: ``(L,)`` bool, ``True`` for currently-masked positions
            that are eligible to remain masked.
        n_keep_masked: number of positions that must stay masked this step.

    Returns:
        ``(L,)`` bool tensor, ``True`` for positions to keep masked.
    """
    L = confidences.shape[0]
    keep = torch.zeros(L, dtype=torch.bool, device=confidences.device)
    cand_idx = candidate_mask.nonzero(as_tuple=False).flatten()
    if cand_idx.numel() == 0 or n_keep_masked <= 0:
        return keep
    cand_conf = confidences[cand_idx]
    chosen = cand_idx[_topk_lowest(cand_conf, n_keep_masked)]
    keep[chosen] = True
    return keep


def adaptive_remask(
    confidences: torch.Tensor,
    current_pred: torch.Tensor,
    history: Sequence[torch.Tensor],
    t: float,
    candidate_mask: torch.Tensor,
    n_keep_masked: int,
    *,
    gamma: float = GAMMA_DEFAULT,
    K: int = LOOKBACK_K_DEFAULT,
    tau0: float = TAU0_DEFAULT,
    tau1: float = TAU1_DEFAULT,
) -> torch.Tensor:
    """Adaptive confidence-guided remasking (Eqs. 5-6).

    A candidate position is *selected* for remasking when its confidence is below
    the time-dependent threshold ``tau(t)`` **and** its stability is below
    ``gamma``. To respect the reverse-process masked fraction we then force the
    number kept masked to exactly ``n_keep_masked``:

    * if more positions are selected than required, keep the least-confident ones;
    * if fewer are selected, top up with the least-confident remaining candidates
      (paper: "adding extra positions in increasing order of confidence").

    Returns:
        ``(L,)`` bool tensor, ``True`` for positions to keep masked.
    """
    L = confidences.shape[0]
    keep = torch.zeros(L, dtype=torch.bool, device=confidences.device)
    cand_idx = candidate_mask.nonzero(as_tuple=False).flatten()
    if cand_idx.numel() == 0 or n_keep_masked <= 0:
        return keep

    tau = time_threshold(t, tau0, tau1)
    stab = stability_score(history, current_pred, K=K)

    cand_conf = confidences[cand_idx]
    cand_stab = stab[cand_idx]
    selected = (cand_conf < tau) & (cand_stab < gamma)      # bool over candidates
    sel_local = selected.nonzero(as_tuple=False).flatten()
    n_sel = int(sel_local.numel())

    if n_sel >= n_keep_masked:
        # too many qualify -> keep the least confident among the selected
        sel_conf = cand_conf[sel_local]
        keep_local = sel_local[_topk_lowest(sel_conf, n_keep_masked)]
    else:
        # take all selected, then top up by lowest confidence among the rest
        keep_local = sel_local
        remaining = (~selected).nonzero(as_tuple=False).flatten()
        if remaining.numel() > 0:
            rem_conf = cand_conf[remaining]
            topup = remaining[_topk_lowest(rem_conf, n_keep_masked - n_sel)]
            keep_local = torch.cat([keep_local, topup])

    keep[cand_idx[keep_local]] = True
    return keep
