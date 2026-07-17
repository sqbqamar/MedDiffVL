"""Lightweight projector and modality-cue classifier."""
from __future__ import annotations

import torch
import torch.nn as nn


class Projector(nn.Module):
    """Two-layer MLP with GELU mapping vision features to the LM embedding space."""

    def __init__(self, in_dim: int, hidden_dim: int, out_dim: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, out_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:  # (B, T, in_dim) -> (B, T, out_dim)
        return self.net(x)


class ModalityClassifier(nn.Module):
    """Predicts the imaging modality from pooled visual tokens.

    Trained jointly with the alignment stage; at inference its argmax provides
    the modality cue used by the length policy and the modality-cue token.
    """

    def __init__(self, in_dim: int, modalities):
        super().__init__()
        self.modalities = list(modalities)
        self.head = nn.Linear(in_dim, len(self.modalities))

    def forward(self, visual_tokens: torch.Tensor) -> torch.Tensor:  # (B, T, D) -> (B, n_mod)
        pooled = visual_tokens.mean(dim=1)
        return self.head(pooled)

    @torch.no_grad()
    def predict(self, visual_tokens: torch.Tensor):
        idx = self.forward(visual_tokens).argmax(dim=-1)
        return [self.modalities[i] for i in idx.tolist()]
