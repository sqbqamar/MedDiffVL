"""Masked-diffusion training objective.

Implements the conditional masked-prediction loss from the paper (Eq. 3, and its
conditional form Eq. 4):

    L_diff = - E_{t, r0, rt} [ (1/t) * sum_j 1[r_t^j = M] log p_theta(r0^j | X_v, u0, rt) ]

Only masked response positions contribute, and each sequence's contribution is
reweighted by ``1/t`` to correct for the masking proportion.
"""
from __future__ import annotations

import torch
import torch.nn.functional as F


def diffusion_loss(
    logits: torch.Tensor,
    targets: torch.Tensor,
    masked: torch.Tensor,
    t: torch.Tensor,
    *,
    reduction: str = "mean",
) -> torch.Tensor:
    """Compute the masked-diffusion cross-entropy loss.

    Args:
        logits:  ``(B, L, V)`` predicted logits over the vocabulary.
        targets: ``(B, L)`` clean token ids ``r0``.
        masked:  ``(B, L)`` bool tensor, ``True`` on positions that were masked
                 in the forward process (only these are supervised).
        t:       ``(B,)`` diffusion times used to build ``rt`` (for 1/t weighting).
        reduction: ``"mean"`` (default), ``"sum"`` or ``"none"``.

    Returns:
        Scalar loss (``mean``/``sum``) or per-sequence loss (``none``).
    """
    B, L, V = logits.shape
    token_logprob = F.log_softmax(logits, dim=-1)
    tgt_logprob = token_logprob.gather(-1, targets.unsqueeze(-1)).squeeze(-1)  # (B, L)

    m = masked.to(tgt_logprob.dtype)
    # per-sequence sum of -logp over masked positions, weighted by 1/t
    per_seq_nll = -(tgt_logprob * m).sum(dim=1)            # (B,)
    per_seq = per_seq_nll / t.clamp_min(1e-6)              # (B,)

    if reduction == "none":
        return per_seq
    if reduction == "sum":
        return per_seq.sum()
    if reduction == "mean":
        # average over the number of masked tokens for a stable scale
        denom = m.sum().clamp_min(1.0)
        return (per_seq.sum() * B) / denom if False else per_seq.mean()
    raise ValueError(f"unknown reduction {reduction!r}")
