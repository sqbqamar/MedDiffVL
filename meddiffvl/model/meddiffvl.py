"""MedDiffVL: the assembled vision-language masked-diffusion model.

Composes a frozen vision encoder, a two-layer projector, a modality classifier,
and a masked-diffusion LM backbone. Visual tokens (plus a modality-cue token) are
prepended to the text on the diffusion canvas; the backbone predicts clean tokens
on masked response positions.

The class exposes:
* :meth:`response_logits` - logits over response positions (used for the loss);
* :meth:`make_predict_fn` - a closure for the reverse sampler;
* :meth:`generate` - end-to-end decoding with the length policy, sampler, and
  reliability gate.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import List, Optional

import torch
import torch.nn as nn

from .vision_encoder import VisionEncoder
from .diffusion_lm import DiffusionLM
from .projector import Projector, ModalityClassifier
from ..diffusion.sampler import generate as run_sampler
from ..decode.length_policy import LengthPolicy
from ..decode.reliability_gate import ReliabilityGate

DEFAULT_MODALITIES = ["cxr", "ct", "mri", "histology", "gross", "ultrasound"]


@dataclass
class MedDiffVLConfig:
    vocab_size: int = 256
    hidden_dim: int = 64
    mask_id: int = 1
    vision_model: str = "google/siglip2-so400m-patch14-384"
    lm_model: str = "GSAI-ML/LLaDA-8B-Instruct"
    modalities: List[str] = field(default_factory=lambda: list(DEFAULT_MODALITIES))
    dummy: bool = False  # True => CPU-testable stand-in backbones


class MedDiffVL(nn.Module):
    def __init__(self, config: MedDiffVLConfig):
        super().__init__()
        self.config = config
        self.vision = VisionEncoder(
            config.vision_model, dummy=config.dummy, hidden_dim=config.hidden_dim)
        self.lm = DiffusionLM(
            config.lm_model, dummy=config.dummy,
            vocab_size=config.vocab_size, hidden_dim=config.hidden_dim)
        self.projector = Projector(
            self.vision.hidden_size, self.lm.hidden_size * 2, self.lm.hidden_size)
        self.modality_clf = ModalityClassifier(self.lm.hidden_size, config.modalities)
        # learned modality-cue embedding table (one vector per modality)
        self.modality_embed = nn.Embedding(len(config.modalities), self.lm.hidden_size)
        self.length_policy = LengthPolicy()
        self.gate = ReliabilityGate()

    # ----- encoding -------------------------------------------------------
    def encode_image(self, pixel_values: torch.Tensor) -> torch.Tensor:
        feats = self.vision(pixel_values)            # (B, T, Dv)
        return self.projector(feats)                 # (B, T, D)

    def _modality_token(self, visual_tokens: torch.Tensor,
                        modality_idx: Optional[torch.Tensor]) -> torch.Tensor:
        if modality_idx is None:
            modality_idx = self.modality_clf(visual_tokens).argmax(dim=-1)
        return self.modality_embed(modality_idx).unsqueeze(1)   # (B, 1, D)

    def _context_embeds(self, pixel_values, prompt_ids, modality_idx=None):
        vis = self.encode_image(pixel_values)                  # (B, Tv, D)
        mod = self._modality_token(vis, modality_idx)          # (B, 1, D)
        txt = self.lm.embed_tokens(prompt_ids)                 # (B, Pp, D)
        ctx = torch.cat([vis, mod, txt], dim=1)
        offset = vis.shape[1] + mod.shape[1] + txt.shape[1]
        return ctx, offset

    # ----- training -------------------------------------------------------
    def response_logits(self, pixel_values, prompt_ids, response_tokens,
                        modality_idx=None) -> torch.Tensor:
        """Logits over the response positions for (possibly masked) response_tokens."""
        ctx, offset = self._context_embeds(pixel_values, prompt_ids, modality_idx)
        resp = self.lm.embed_tokens(response_tokens)           # (B, Lr, D)
        full = torch.cat([ctx, resp], dim=1)
        logits = self.lm(inputs_embeds=full)                   # (B, T, V)
        return logits[:, offset:, :]                           # (B, Lr, V)

    # ----- inference ------------------------------------------------------
    def make_predict_fn(self, pixel_values, prompt_ids, modality_idx=None):
        """Return predict_fn(response_canvas_ids)->logits aligned to the canvas."""
        ctx, offset = self._context_embeds(pixel_values, prompt_ids, modality_idx)

        def predict_fn(canvas_ids: torch.Tensor) -> torch.Tensor:
            resp = self.lm.embed_tokens(canvas_ids)            # (1, L, D)
            full = torch.cat([ctx, resp], dim=1)
            logits = self.lm(inputs_embeds=full)
            return logits[:, offset:, :]

        return predict_fn

    @torch.no_grad()
    def generate(self, pixel_values, prompt_ids, *, question_type="short_desc",
                 uncertainty=0.0, block_len=64, steps=256, strategy="adaptive",
                 modality_idx=None):
        """Decode a response (token ids) with policy-driven length and remasking."""
        vis = self.encode_image(pixel_values)
        modality = self.modality_clf.predict(vis)[0]
        L = self.length_policy.target_length(question_type, modality, uncertainty)
        L = self.length_policy.round_to_block(L, block_len)
        predict_fn = self.make_predict_fn(pixel_values, prompt_ids, modality_idx)
        tokens = run_sampler(
            predict_fn, length=L, mask_id=self.config.mask_id,
            block_len=block_len, steps=steps, strategy=strategy,
            device=pixel_values.device)
        return tokens, modality, L
