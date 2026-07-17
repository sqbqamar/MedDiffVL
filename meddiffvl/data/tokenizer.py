"""Tokenizers.

``CharTokenizer`` is a tiny, dependency-free char-level tokenizer used for CPU
tests and examples. ``HFTokenizer`` wraps the real LLaDA tokenizer for actual
training/inference. Both reserve id 0 = pad and id 1 = mask ([M]).
"""
from __future__ import annotations

from typing import List

PAD_ID = 0
MASK_ID = 1
_FIRST_TOKEN = 2  # ids 0,1 reserved


class CharTokenizer:
    """Deterministic char-level tokenizer over a fixed vocabulary size."""

    def __init__(self, vocab_size: int = 256):
        self.vocab_size = vocab_size
        self.pad_id = PAD_ID
        self.mask_id = MASK_ID

    def encode(self, text: str) -> List[int]:
        ids = []
        for ch in text:
            ids.append(_FIRST_TOKEN + (ord(ch) % (self.vocab_size - _FIRST_TOKEN)))
        return ids

    def decode(self, ids: List[int]) -> str:
        out = []
        for i in ids:
            if i in (self.pad_id, self.mask_id):
                continue
            out.append(chr(_FIRST_TOKEN + ((i - _FIRST_TOKEN) %
                       (self.vocab_size - _FIRST_TOKEN))))
        return "".join(out)


class HFTokenizer:  # pragma: no cover - requires transformers + weights
    """Thin wrapper around a HuggingFace tokenizer (real runs)."""

    def __init__(self, model_name: str = "GSAI-ML/LLaDA-8B-Instruct"):
        from transformers import AutoTokenizer
        self.tok = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)
        self.mask_id = self.tok.mask_token_id if self.tok.mask_token_id is not None else MASK_ID
        self.pad_id = self.tok.pad_token_id if self.tok.pad_token_id is not None else PAD_ID
        self.vocab_size = self.tok.vocab_size

    def encode(self, text: str) -> List[int]:
        return self.tok.encode(text, add_special_tokens=False)

    def decode(self, ids: List[int]) -> str:
        return self.tok.decode(ids, skip_special_tokens=True)
