#!/usr/bin/env python3
"""Generate a response for one image + question, with the reliability gate.

CPU demo:
    python scripts/generate.py --dummy --question "What does the image show?"
"""
from __future__ import annotations

import argparse

import torch

from meddiffvl.model import MedDiffVL, MedDiffVLConfig
from meddiffvl.data import CharTokenizer
from meddiffvl.utils import set_seed


def main():
    p = argparse.ArgumentParser(description="MedDiffVL generation demo")
    p.add_argument("--question", type=str, default="Describe the image.")
    p.add_argument("--question-type", type=str, default="short_desc")
    p.add_argument("--uncertainty", type=float, default=0.0)
    p.add_argument("--strategy", type=str, default="adaptive",
                   choices=["adaptive", "low_confidence"])
    p.add_argument("--steps", type=int, default=16)
    p.add_argument("--block-len", type=int, default=8)
    p.add_argument("--dummy", action="store_true")
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()
    set_seed(args.seed)

    cfg = MedDiffVLConfig(vocab_size=64, hidden_dim=32, dummy=True) if args.dummy \
        else MedDiffVLConfig()
    model = MedDiffVL(cfg).eval()
    tok = CharTokenizer(vocab_size=cfg.vocab_size)

    pixel_values = torch.rand(1, 3, 8, 8)            # replace with real preprocessing
    prompt_ids = torch.tensor([tok.encode(args.question)[: 16] or [2]])

    tokens, modality, L = model.generate(
        pixel_values, prompt_ids, question_type=args.question_type,
        uncertainty=args.uncertainty, strategy=args.strategy,
        block_len=args.block_len, steps=args.steps)
    answer = tok.decode(tokens.tolist())

    # reliability gate (visual-evidence / confidence scores are placeholders here;
    # real runs derive them from attention and answer confidence)
    gated = model.gate.apply(answer or "(empty)", visual_evidence=0.8,
                             answer_confidence=0.8)
    print(f"[modality] {modality}  [target length] {L}")
    print(f"[raw]   {answer!r}")
    print(f"[gated] {gated!r}")


if __name__ == "__main__":
    main()
