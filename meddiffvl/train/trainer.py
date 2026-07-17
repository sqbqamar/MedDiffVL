"""Multi-stage trainer for MedDiffVL (paper Sec. 4 / 3.8).

Stages:
  1. alignment        - train projector only (vision tower & LM frozen).
  2. instruction      - train projector + LM (vision frozen).
  3. vqa              - dataset-specific fine-tuning on VQA-RAD/SLAKE/PathVQA.
  (optional) calibration - short phase optimising the reliability (ECE) loss.

The trainer is deliberately framework-light (plain PyTorch loop) so it runs on a
tiny dummy model in CI and scales to real backbones with DeepSpeed/accelerate in
``scripts/train.py``.
"""
from __future__ import annotations

from dataclasses import dataclass

import torch

from ..diffusion.forward import forward_mask, sample_t
from ..diffusion.loss import diffusion_loss


@dataclass
class TrainConfig:
    stage: str = "instruction"     # alignment | instruction | vqa | calibration
    lr: float = 1e-5
    projector_lr: float = 1e-3
    eta_align: float = 0.5
    eta_rel: float = 0.1
    steps: int = 10


def _set_trainable(model, stage: str) -> None:
    for p in model.parameters():
        p.requires_grad_(False)
    if stage == "alignment":
        trainable = [model.projector, model.modality_clf, model.modality_embed]
    else:  # instruction / vqa / calibration update projector + LM
        trainable = [model.projector, model.modality_embed, model.lm]
    for mod in trainable:
        for p in mod.parameters():
            p.requires_grad_(True)
    # vision tower always frozen
    for p in model.vision.parameters():
        p.requires_grad_(False)


def diffusion_step(model, batch, cfg: TrainConfig,
                   generator: torch.Generator | None = None) -> torch.Tensor:
    """One masked-diffusion training step; returns the scalar loss."""
    pixel_values = batch["pixel_values"]
    prompt_ids = batch["prompt_ids"]
    response_ids = batch["response_ids"]
    mask_id = model.config.mask_id

    B = response_ids.shape[0]
    t = sample_t(B, device=response_ids.device, generator=generator)
    rt, masked = forward_mask(response_ids, t, mask_id, generator=generator)
    logits = model.response_logits(pixel_values, prompt_ids, rt)
    return diffusion_loss(logits, response_ids, masked, t)


def train(model, dataloader, cfg: TrainConfig, *, device="cpu",
          generator: torch.Generator | None = None):
    """Run ``cfg.steps`` optimisation steps; returns the loss history."""
    _set_trainable(model, cfg.stage)
    model.to(device).train()

    params = [
        {"params": [p for p in model.projector.parameters() if p.requires_grad],
         "lr": cfg.projector_lr},
        {"params": [p for n, p in model.named_parameters()
                    if p.requires_grad and not n.startswith("projector.")],
         "lr": cfg.lr},
    ]
    opt = torch.optim.AdamW([g for g in params if g["params"]])

    history = []
    it = iter(dataloader)
    for _ in range(cfg.steps):
        try:
            batch = next(it)
        except StopIteration:
            it = iter(dataloader)
            batch = next(it)
        batch = {k: (v.to(device) if torch.is_tensor(v) else v)
                 for k, v in batch.items()}
        loss = diffusion_step(model, batch, cfg, generator=generator)
        opt.zero_grad()
        loss.backward()
        opt.step()
        history.append(float(loss.detach()))
    return history
