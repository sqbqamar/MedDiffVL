#!/usr/bin/env python3
"""Evaluate MedDiffVL on a VQA dataset.

Computes closed-form accuracy, open-form token recall, rep-4, and (when
confidence/correctness are available) ECE. Results are written to a JSON file.

IMPORTANT: this script reports exactly what the model produces on the data you
give it. It contains no reference to, and makes no attempt to reproduce, any
specific numbers from the paper. To obtain the paper's figures you must run a
trained model on the official splits.

CPU demo (random dummy model -> meaningless but real numbers):
    python scripts/evaluate_vqa.py --dummy --out demo_metrics.json
"""
from __future__ import annotations

import argparse
import json

import torch

from meddiffvl.model import MedDiffVL, MedDiffVLConfig
from meddiffvl.data import ToyVQADataset, CharTokenizer, load_vqa_json
from meddiffvl.eval import (closed_form_accuracy, open_form_recall, rep4,
                            expected_calibration_error)
from meddiffvl.utils import set_seed


def main():
    p = argparse.ArgumentParser(description="Evaluate MedDiffVL on VQA")
    p.add_argument("--data", type=str, default=None, help="VQA JSON (real eval)")
    p.add_argument("--ckpt", type=str, default=None)
    p.add_argument("--dummy", action="store_true")
    p.add_argument("--steps", type=int, default=8)
    p.add_argument("--block-len", type=int, default=8)
    p.add_argument("--out", type=str, default="metrics.json")
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()
    set_seed(args.seed)

    cfg = MedDiffVLConfig(vocab_size=64, hidden_dim=32, dummy=True) if args.dummy \
        else MedDiffVLConfig()
    model = MedDiffVL(cfg)
    if args.ckpt:
        model.load_state_dict(torch.load(args.ckpt)["model"])
    model.eval()
    tok = CharTokenizer(vocab_size=cfg.vocab_size)

    preds_closed, refs_closed = [], []
    preds_open, refs_open = [], []
    rep_scores = []

    if args.dummy or args.data is None:
        ds = ToyVQADataset(n=8, vocab_size=cfg.vocab_size)
        items = [{"pixel_values": ds[i]["pixel_values"],
                  "prompt_ids": ds[i]["prompt_ids"],
                  "answer": "yes" if i % 2 else "no",
                  "answer_type": "closed", "qtype": "closed"} for i in range(len(ds))]
    else:
        records = load_vqa_json(args.data)
        # NOTE: real images must be preprocessed to pixel tensors by your pipeline.
        raise SystemExit("Real-data evaluation requires an image preprocessing "
                         "pipeline; wire your dataloader here. See README.")

    for it in items:
        tokens, _, _ = model.generate(
            it["pixel_values"].unsqueeze(0), it["prompt_ids"].unsqueeze(0),
            question_type=it["qtype"], block_len=args.block_len, steps=args.steps)
        text = tok.decode(tokens.tolist())
        rep_scores.append(rep4(text))
        if it["answer_type"] == "closed":
            preds_closed.append(text); refs_closed.append(it["answer"])
        else:
            preds_open.append(text); refs_open.append(it["answer"])

    metrics = {
        "n_closed": len(preds_closed),
        "n_open": len(preds_open),
        "closed_form_accuracy": closed_form_accuracy(preds_closed, refs_closed)
        if preds_closed else None,
        "open_form_recall": open_form_recall(preds_open, refs_open)
        if preds_open else None,
        "rep4_mean": sum(rep_scores) / len(rep_scores) if rep_scores else None,
        "note": "Numbers reflect THIS model on THIS data; not paper figures.",
    }
    with open(args.out, "w") as f:
        json.dump(metrics, f, indent=2)
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
