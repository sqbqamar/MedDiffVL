import torch
from meddiffvl.diffusion.sampler import generate
from meddiffvl.model import MedDiffVL, MedDiffVLConfig
from meddiffvl.data import ToyVQADataset, collate_vqa
from meddiffvl.train import train, TrainConfig
from meddiffvl.utils import set_seed
from torch.utils.data import DataLoader


def _const_predict_fn(token: int, vocab: int):
    """Predictor that always argmaxes to `token` with high confidence."""
    def fn(canvas: torch.Tensor) -> torch.Tensor:
        L = canvas.shape[1]
        logits = torch.zeros(1, L, vocab)
        logits[..., token] = 10.0
        return logits
    return fn


def test_sampler_fills_all_positions():
    out = generate(_const_predict_fn(5, 16), length=8, mask_id=1,
                   block_len=4, steps=8, strategy="adaptive")
    assert out.shape == (8,)
    assert (out != 1).all()          # no mask token left
    assert (out == 5).all()          # converged to predicted token


def test_sampler_low_confidence_strategy_runs():
    out = generate(_const_predict_fn(7, 16), length=8, mask_id=1,
                   block_len=8, steps=8, strategy="low_confidence")
    assert out.shape == (8,) and (out != 1).all()


def test_sampler_requires_divisible_block():
    import pytest
    with pytest.raises(ValueError):
        generate(_const_predict_fn(3, 16), length=7, mask_id=1, block_len=4)


def _tiny_model():
    set_seed(0)
    cfg = MedDiffVLConfig(vocab_size=64, hidden_dim=32, mask_id=1, dummy=True)
    return MedDiffVL(cfg)


def test_end_to_end_train_and_generate():
    model = _tiny_model()
    ds = ToyVQADataset(n=8, vocab_size=64, prompt_len=4, resp_len=6)
    dl = DataLoader(ds, batch_size=4, collate_fn=collate_vqa)

    history = train(model, dl, TrainConfig(stage="instruction", steps=5),
                    generator=torch.Generator().manual_seed(0))
    assert len(history) == 5
    assert all(torch.isfinite(torch.tensor(h)) for h in history)

    # generation end-to-end through the full model (policy + sampler)
    model.eval()
    item = ds[0]
    tokens, modality, L = model.generate(
        item["pixel_values"].unsqueeze(0), item["prompt_ids"].unsqueeze(0),
        question_type="closed", block_len=8, steps=8)
    assert tokens.shape[0] == L
    assert (tokens != model.config.mask_id).all()
    assert modality in model.config.modalities


def test_alignment_stage_trains_projector_only():
    model = _tiny_model()
    ds = ToyVQADataset(n=8, vocab_size=64, prompt_len=4, resp_len=6)
    dl = DataLoader(ds, batch_size=4, collate_fn=collate_vqa)
    train(model, dl, TrainConfig(stage="alignment", steps=2))
    # vision tower must stay frozen
    assert all(not p.requires_grad for p in model.vision.parameters())
    # projector must be trainable in alignment stage
    assert any(p.requires_grad for p in model.projector.parameters())
