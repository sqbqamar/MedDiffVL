"""Frozen vision encoder.

Wraps a SigLIP-2 image encoder from HuggingFace ``transformers`` when available.
For CI / CPU smoke tests (and any environment without the weights) it falls back
to a small deterministic random-projection encoder with the same interface, so
the rest of the pipeline can be exercised end-to-end without a multi-GB download.
"""
from __future__ import annotations

import torch
import torch.nn as nn


class _DummyVisionEncoder(nn.Module):
    """Deterministic stand-in producing patch features of the right shape."""

    def __init__(self, hidden_dim: int = 64, num_patches: int = 16, in_ch: int = 3):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.num_patches = num_patches
        self.proj = nn.Linear(in_ch, hidden_dim)
        for p in self.parameters():
            p.requires_grad_(False)

    def forward(self, pixel_values: torch.Tensor) -> torch.Tensor:
        # pixel_values: (B, C, H, W) -> average-pool to num_patches tokens
        B = pixel_values.shape[0]
        x = pixel_values.flatten(2).mean(-1)            # (B, C)
        feat = self.proj(x).unsqueeze(1)                # (B, 1, D)
        return feat.expand(B, self.num_patches, self.hidden_dim).contiguous()


class VisionEncoder(nn.Module):
    def __init__(self, model_name: str = "google/siglip2-so400m-patch14-384",
                 dummy: bool = False, hidden_dim: int = 64):
        super().__init__()
        self.dummy = dummy
        self.model_name = model_name
        if dummy:
            self.backbone = _DummyVisionEncoder(hidden_dim=hidden_dim)
            self.hidden_size = hidden_dim
            return
        try:  # pragma: no cover - exercised only with real weights
            from transformers import AutoModel
            self.backbone = AutoModel.from_pretrained(model_name).vision_model
            self.hidden_size = self.backbone.config.hidden_size
            self.eval()
            for p in self.backbone.parameters():
                p.requires_grad_(False)
        except Exception as exc:  # noqa: BLE001
            raise RuntimeError(
                f"Could not load SigLIP-2 ({model_name}). Install `transformers` and "
                f"ensure the weights are available, or construct with dummy=True for "
                f"CPU testing. Original error: {exc}"
            ) from exc

    @torch.no_grad()
    def forward(self, pixel_values: torch.Tensor) -> torch.Tensor:
        if self.dummy:
            return self.backbone(pixel_values)
        out = self.backbone(pixel_values=pixel_values)  # pragma: no cover
        return out.last_hidden_state                    # pragma: no cover
