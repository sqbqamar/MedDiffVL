"""Auxiliary training losses (paper Sec. 3.8).

* :func:`infonce_alignment` - contrastive visual-text alignment loss used in the
  alignment stage (L_align).
* :func:`ece_surrogate` - a smooth, differentiable binned-ECE surrogate used by
  the post-training calibration stage (L_rel).

Caveat (documented in the paper's limitations): because ``ece_surrogate``
directly minimises a binned-ECE objective, a low *reported* ECE partially
reflects optimising the reported metric. Calibration claims should additionally
be checked against post-hoc methods on a disjoint split.
"""
from __future__ import annotations

import torch
import torch.nn.functional as F


def infonce_alignment(image_emb: torch.Tensor, text_emb: torch.Tensor,
                      temperature: float = 0.07) -> torch.Tensor:
    """Symmetric InfoNCE between L2-normalised pooled image and text embeddings.

    Args:
        image_emb: ``(B, D)`` pooled visual embeddings.
        text_emb:  ``(B, D)`` pooled caption embeddings.
    """
    img = F.normalize(image_emb, dim=-1)
    txt = F.normalize(text_emb, dim=-1)
    logits = img @ txt.t() / temperature           # (B, B)
    target = torch.arange(img.shape[0], device=img.device)
    return 0.5 * (F.cross_entropy(logits, target) +
                  F.cross_entropy(logits.t(), target))


def ece_surrogate(confidences: torch.Tensor, correct: torch.Tensor,
                  n_bins: int = 10) -> torch.Tensor:
    """Differentiable binned-ECE surrogate.

    Soft-assigns each sample to confidence bins with a triangular kernel and
    penalises the gap between per-bin accuracy and mean confidence.
    """
    conf = confidences.clamp(0, 1)
    corr = correct.float()
    centers = torch.linspace(0.5 / n_bins, 1 - 0.5 / n_bins, n_bins,
                             device=conf.device)
    width = 1.0 / n_bins
    # soft bin membership (B, n_bins)
    dist = (conf.unsqueeze(1) - centers.unsqueeze(0)).abs()
    w = (1.0 - dist / width).clamp_min(0.0)
    w = w / w.sum(dim=1, keepdim=True).clamp_min(1e-8)
    bin_w = w.sum(dim=0).clamp_min(1e-8)                # (n_bins,)
    bin_acc = (w * corr.unsqueeze(1)).sum(0) / bin_w
    bin_conf = (w * conf.unsqueeze(1)).sum(0) / bin_w
    weights = bin_w / bin_w.sum()
    return (weights * (bin_acc - bin_conf).abs()).sum()
