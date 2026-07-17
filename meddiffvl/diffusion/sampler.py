"""Reverse-diffusion sampler (paper Algorithm 1).

Generation starts from a fully masked response and iteratively reconstructs it.
A ``predict_fn`` maps the current token sequence to logits, which keeps the
sampler independent of any particular backbone and therefore unit-testable with
a tiny dummy predictor.

Semi-autoregressive decoding: a response of length ``L`` is split into ``L / B``
blocks decoded left-to-right; each block runs ``round(Z * B / L)`` reverse steps.
Setting ``B == L`` recovers plain (non-blockwise) diffusion decoding.
"""
from __future__ import annotations

from typing import Callable, List

import torch
import torch.nn.functional as F

from .remasking import adaptive_remask, low_confidence_remask

PredictFn = Callable[[torch.Tensor], torch.Tensor]  # (1, L) long -> (1, L, V) float


def _block_keep_schedule(block_len: int, n_steps: int) -> List[int]:
    """Number of positions to keep masked after each step (linear schedule)."""
    keeps = []
    for i in range(n_steps):
        frac_unmasked = (i + 1) / n_steps
        keeps.append(int(round(block_len * (1.0 - frac_unmasked))))
    keeps[-1] = 0  # everything committed by the last step
    return keeps


@torch.no_grad()
def generate(
    predict_fn: PredictFn,
    *,
    length: int,
    mask_id: int,
    block_len: int | None = None,
    steps: int | None = None,
    strategy: str = "adaptive",
    prefix: torch.Tensor | None = None,
    device=None,
    remask_kwargs: dict | None = None,
) -> torch.Tensor:
    """Run reverse diffusion and return generated token ids.

    Args:
        predict_fn: maps ``(1, L_full)`` token ids to ``(1, L_full, V)`` logits.
        length: response length ``L`` to generate.
        mask_id: absorbing ``[M]`` token id.
        block_len: block length ``B`` (defaults to ``length`` => no blocking).
        steps: total sampling steps ``Z`` (defaults to ``length``).
        strategy: ``"adaptive"`` (paper) or ``"low_confidence"`` (MaskGIT).
        prefix: optional ``(P,)`` long tensor of conditioning tokens (prompt /
            image placeholders) prepended to the response on the canvas.
        remask_kwargs: extra kwargs forwarded to the remasking rule.

    Returns:
        ``(length,)`` long tensor of generated response token ids.
    """
    device = device or (prefix.device if prefix is not None else "cpu")
    L, B, Z = length, (block_len or length), (steps or length)
    remask_kwargs = remask_kwargs or {}
    if L % B != 0:
        raise ValueError(f"length ({L}) must be divisible by block_len ({B})")

    P = 0 if prefix is None else prefix.shape[0]
    canvas = torch.full((1, P + L), mask_id, dtype=torch.long, device=device)
    if prefix is not None:
        canvas[0, :P] = prefix.to(device)

    n_blocks = L // B
    steps_per_block = max(1, int(round(Z * B / L)))

    for b in range(n_blocks):
        lo = P + b * B
        hi = lo + B
        history: List[torch.Tensor] = []
        keep_sched = _block_keep_schedule(B, steps_per_block)

        for step in range(steps_per_block):
            t = 1.0 - step / steps_per_block            # diffusion time for this step
            logits = predict_fn(canvas)                 # (1, L_full, V)
            block_logits = logits[0, lo:hi]             # (B, V)
            probs = F.softmax(block_logits, dim=-1)
            conf, pred = probs.max(dim=-1)              # (B,), (B,)

            cur_mask = (canvas[0, lo:hi] == mask_id)     # currently-masked in block
            n_keep = min(keep_sched[step], int(cur_mask.sum()))

            if strategy == "adaptive":
                keep_masked = adaptive_remask(
                    conf, pred, history, t, cur_mask, n_keep, **remask_kwargs)
            elif strategy == "low_confidence":
                keep_masked = low_confidence_remask(conf, cur_mask, n_keep)
            else:
                raise ValueError(f"unknown strategy {strategy!r}")

            # commit positions that are currently masked and not kept masked
            commit = cur_mask & (~keep_masked)
            block_tokens = canvas[0, lo:hi]
            block_tokens[commit] = pred[commit]
            block_tokens[keep_masked] = mask_id
            canvas[0, lo:hi] = block_tokens

            history.append(pred.detach().clone())

        # safety: commit anything still masked in this block using a final pass
        still = (canvas[0, lo:hi] == mask_id)
        if still.any():
            logits = predict_fn(canvas)
            pred = logits[0, lo:hi].argmax(dim=-1)
            bt = canvas[0, lo:hi]
            bt[still] = pred[still]
            canvas[0, lo:hi] = bt

    return canvas[0, P:].clone()
