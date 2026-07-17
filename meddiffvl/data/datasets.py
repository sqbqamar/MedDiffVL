"""Datasets and collation for MedDiffVL.

Real data: ``load_vqa_json`` reads the VQA-RAD / SLAKE / PathVQA splits in a
common JSON schema (one object per QA pair)::

    {"image": "img_0001.jpg", "question": "...", "answer": "yes",
     "answer_type": "closed", "modality": "cxr"}

For CI and examples, ``ToyVQADataset`` produces deterministic synthetic tensors
with the exact interface the model and trainer expect, so nothing needs to be
downloaded.
"""
from __future__ import annotations

import json
import os
from dataclasses import dataclass
from typing import Dict, List, Optional

import torch
from torch.utils.data import Dataset

from .tokenizer import CharTokenizer


@dataclass
class VQARecord:
    image: str
    question: str
    answer: str
    answer_type: str = "open"   # "closed" or "open"
    modality: str = "cxr"


def load_vqa_json(path: str) -> List[VQARecord]:
    with open(path, "r", encoding="utf-8") as f:
        raw = json.load(f)
    recs = []
    for r in raw:
        recs.append(VQARecord(
            image=r["image"], question=r["question"], answer=str(r["answer"]),
            answer_type=r.get("answer_type", "open"),
            modality=r.get("modality", "cxr")))
    return recs


class ToyVQADataset(Dataset):
    """Synthetic dataset returning model-ready tensors (deterministic)."""

    def __init__(self, n: int = 16, prompt_len: int = 6, resp_len: int = 8,
                 vocab_size: int = 256, img_size: int = 8, seed: int = 0):
        self.n = n
        self.prompt_len = prompt_len
        self.resp_len = resp_len
        self.vocab_size = vocab_size
        self.img_size = img_size
        self.g = torch.Generator().manual_seed(seed)
        self._items = [self._make(i) for i in range(n)]

    def _make(self, i: int) -> Dict[str, torch.Tensor]:
        gen = torch.Generator().manual_seed(1000 + i)
        return {
            "pixel_values": torch.rand(3, self.img_size, self.img_size, generator=gen),
            # text token ids are >= 2 (0 pad, 1 mask reserved)
            "prompt_ids": torch.randint(2, self.vocab_size, (self.prompt_len,), generator=gen),
            "response_ids": torch.randint(2, self.vocab_size, (self.resp_len,), generator=gen),
        }

    def __len__(self):
        return self.n

    def __getitem__(self, idx):
        return self._items[idx]


def collate_vqa(batch: List[Dict[str, torch.Tensor]]) -> Dict[str, torch.Tensor]:
    """Stack a list of toy items into batched tensors (equal lengths assumed)."""
    return {
        "pixel_values": torch.stack([b["pixel_values"] for b in batch]),
        "prompt_ids": torch.stack([b["prompt_ids"] for b in batch]),
        "response_ids": torch.stack([b["response_ids"] for b in batch]),
    }
