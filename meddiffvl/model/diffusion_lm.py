"""Masked-diffusion language-model backbone.

Wraps an LLaDA-style masked diffusion transformer (bidirectional attention,
clean-token prediction over masked positions). When the real weights are not
available the wrapper falls back to a small bidirectional Transformer encoder
with the same interface so the training/inference pipeline can be tested on CPU.

Interface contract (used by the rest of the codebase and the sampler):
    forward(input_ids, inputs_embeds=None, attention_mask=None) -> logits (B, L, V)
"""
from __future__ import annotations

import torch
import torch.nn as nn


class _DummyDiffusionLM(nn.Module):
    """Tiny bidirectional Transformer with a clean-token-prediction head."""

    def __init__(self, vocab_size: int, hidden_dim: int = 64, n_layers: int = 2,
                 n_heads: int = 4, max_len: int = 512):
        super().__init__()
        self.vocab_size = vocab_size
        self.hidden_size = hidden_dim
        self.embed = nn.Embedding(vocab_size, hidden_dim)
        self.pos = nn.Embedding(max_len, hidden_dim)
        layer = nn.TransformerEncoderLayer(
            d_model=hidden_dim, nhead=n_heads, dim_feedforward=4 * hidden_dim,
            batch_first=True, activation="gelu")
        self.encoder = nn.TransformerEncoder(layer, num_layers=n_layers)
        self.head = nn.Linear(hidden_dim, vocab_size)

    def _backbone(self, h, attention_mask=None):
        L = h.shape[1]
        pos = torch.arange(L, device=h.device).unsqueeze(0)
        h = h + self.pos(pos)
        key_padding = None
        if attention_mask is not None:
            key_padding = ~attention_mask.bool()
        return self.encoder(h, src_key_padding_mask=key_padding)

    def forward(self, input_ids=None, inputs_embeds=None, attention_mask=None):
        if inputs_embeds is None:
            inputs_embeds = self.embed(input_ids)
        h = self._backbone(inputs_embeds, attention_mask)
        return self.head(h)

    def embed_tokens(self, input_ids):
        return self.embed(input_ids)


class DiffusionLM(nn.Module):
    def __init__(self, model_name: str = "GSAI-ML/LLaDA-8B-Instruct",
                 dummy: bool = False, vocab_size: int = 256, hidden_dim: int = 64):
        super().__init__()
        self.dummy = dummy
        self.model_name = model_name
        if dummy:
            self.backbone = _DummyDiffusionLM(vocab_size, hidden_dim=hidden_dim)
            self.hidden_size = self.backbone.hidden_size
            self.vocab_size = vocab_size
            return
        try:  # pragma: no cover - exercised only with real weights
            from transformers import AutoModel, AutoConfig
            cfg = AutoConfig.from_pretrained(model_name, trust_remote_code=True)
            self.backbone = AutoModel.from_pretrained(
                model_name, trust_remote_code=True)
            self.hidden_size = cfg.hidden_size
            self.vocab_size = cfg.vocab_size
        except Exception as exc:  # noqa: BLE001
            raise RuntimeError(
                f"Could not load LLaDA backbone ({model_name}). Install "
                f"`transformers`, ensure the weights are available, or construct "
                f"with dummy=True for CPU testing. Original error: {exc}"
            ) from exc

    def embed_tokens(self, input_ids):
        if self.dummy:
            return self.backbone.embed_tokens(input_ids)
        return self.backbone.get_input_embeddings()(input_ids)  # pragma: no cover

    def forward(self, input_ids=None, inputs_embeds=None, attention_mask=None):
        if self.dummy:
            return self.backbone(input_ids=input_ids, inputs_embeds=inputs_embeds,
                                 attention_mask=attention_mask)
        out = self.backbone(input_ids=input_ids, inputs_embeds=inputs_embeds,  # pragma: no cover
                            attention_mask=attention_mask)
        return out.logits if hasattr(out, "logits") else out  # pragma: no cover
