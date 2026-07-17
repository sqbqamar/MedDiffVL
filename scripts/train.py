#!/usr/bin/env python3
"""Multi-stage training entry point for MedDiffVL.

Examples
--------
CPU smoke run with the dummy backbone (no downloads):
    python scripts/train.py --stage instruction --dummy --steps 5

Real run (requires GPUs, transformers, and the LLaDA / SigLIP-2 weights):
    python scripts/train.py --config configs/stage2_instruction.yaml

This script intentionally does **not** hard-code or assert any target metric.
It trains the model; evaluation is a separate step (scripts/evaluate_vqa.py).
"""
from __future__ import annotations

import argparse

import torch
from torch.utils.data import DataLoader

from meddiffvl.model import MedDiffVL, MedDiffVLConfig
from meddiffvl.train import train, TrainConfig
from meddiffvl.data import ToyVQADataset, collate_vqa
from meddiffvl.utils import set_seed, load_config


def build_argparser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Train MedDiffVL")
    p.add_argument("--config", type=str, default=None, help="YAML config path")
    p.add_argument("--stage", type=str, default="instruction",
                   choices=["alignment", "instruction", "vqa", "calibration"])
    p.add_argument("--steps", type=int, default=10)
    p.add_argument("--batch-size", type=int, default=4)
    p.add_argument("--lr", type=float, default=1e-5)
    p.add_argument("--dummy", action="store_true",
                   help="Use tiny CPU stand-in backbones (for testing/demos).")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--device", type=str, default="cpu")
    p.add_argument("--out", type=str, default=None, help="checkpoint path")
    return p


def main():
    args = build_argparser().parse_args()
    cfg = load_config(args.config) if args.config else {}
    set_seed(args.seed)

    dummy = args.dummy or cfg.get("dummy", False)
    model_cfg = MedDiffVLConfig(
        vocab_size=cfg.get("vocab_size", 64 if dummy else 126000),
        hidden_dim=cfg.get("hidden_dim", 32 if dummy else 4096),
        dummy=dummy,
    )
    model = MedDiffVL(model_cfg)

    # Dataset: real loaders plug in here; the demo uses a synthetic dataset.
    ds = ToyVQADataset(n=cfg.get("n_samples", 16), vocab_size=model_cfg.vocab_size)
    dl = DataLoader(ds, batch_size=args.batch_size, shuffle=True, collate_fn=collate_vqa)

    tcfg = TrainConfig(stage=args.stage, steps=args.steps, lr=args.lr)
    history = train(model, dl, tcfg, device=args.device,
                    generator=torch.Generator().manual_seed(args.seed))

    print(f"[train] stage={args.stage} steps={len(history)} "
          f"loss_first={history[0]:.4f} loss_last={history[-1]:.4f}")
    if args.out:
        torch.save({"model": model.state_dict(), "config": model_cfg.__dict__}, args.out)
        print(f"[train] saved checkpoint -> {args.out}")


if __name__ == "__main__":
    main()
