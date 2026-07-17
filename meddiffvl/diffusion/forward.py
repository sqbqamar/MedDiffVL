"""Forward (absorbing) masking process for masked diffusion language models.

Implements q_{t|0} from the paper (Eq. 1): at diffusion time ``t`` in [0, 1],
each clean token is independently replaced by the absorbing ``mask`` token with
probability ``t`` and kept unchanged with probability ``1 - t``.

These functions are deliberately backbone-agnostic and operate on integer token
tensors, so they can be unit-tested without any model weights.
"""
from __future__ import annotations

import torch


def sample_t(batch_size: int, *, eps: float = 1e-3, device=None,
             generator: torch.Generator | None = None) -> torch.Tensor:
    """Sample one diffusion time per sequence, uniform on (eps, 1].

    ``eps`` keeps ``1/t`` (used by the loss weighting) finite.
    """
    u = torch.rand(batch_size, device=device, generator=generator)
    return u * (1.0 - eps) + eps


def forward_mask(
    r0: torch.Tensor,
    t: torch.Tensor,
    mask_id: int,
    *,
    response_mask: torch.Tensor | None = None,
    generator: torch.Generator | None = None,
):
    """Apply the forward masking process to clean tokens.

    Args:
        r0: ``(B, L)`` long tensor of clean token ids.
        t:  ``(B,)`` float tensor of per-sequence diffusion times in (0, 1].
        mask_id: id of the absorbing ``[M]`` token.
        response_mask: optional ``(B, L)`` bool tensor that is ``True`` only on
            positions that are *eligible* for masking (e.g. the assistant
            response). Prompt / image positions stay clean.
        generator: optional RNG for reproducibility.

    Returns:
        rt: ``(B, L)`` long tensor with masked positions set to ``mask_id``.
        masked: ``(B, L)`` bool tensor, ``True`` where a token was masked.
    """
    if r0.dim() != 2:
        raise ValueError(f"r0 must be (B, L), got {tuple(r0.shape)}")
    if t.shape[0] != r0.shape[0]:
        raise ValueError("t must have one entry per sequence")

    B, L = r0.shape
    probs = t.view(B, 1).expand(B, L)
    noise = torch.rand(B, L, device=r0.device, generator=generator)
    masked = noise < probs
    if response_mask is not None:
        masked = masked & response_mask.bool()

    rt = r0.clone()
    rt[masked] = mask_id
    return rt, masked
