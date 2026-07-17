import torch
from meddiffvl.diffusion.forward import forward_mask, sample_t
from meddiffvl.diffusion.loss import diffusion_loss


def test_sample_t_range():
    t = sample_t(1000, eps=1e-3, generator=torch.Generator().manual_seed(0))
    assert t.min() > 0 and t.max() <= 1.0


def test_forward_mask_uses_mask_id_and_records_positions():
    r0 = torch.randint(2, 50, (4, 20))
    t = torch.full((4,), 0.5)
    rt, masked = forward_mask(r0, t, mask_id=1,
                              generator=torch.Generator().manual_seed(0))
    assert rt.shape == r0.shape and masked.shape == r0.shape
    assert torch.all(rt[masked] == 1)
    assert torch.all(rt[~masked] == r0[~masked])


def test_forward_mask_fraction_tracks_t():
    r0 = torch.randint(2, 50, (64, 256))
    g = torch.Generator().manual_seed(0)
    frac_low = forward_mask(r0, torch.full((64,), 0.1), 1, generator=g)[1].float().mean()
    frac_high = forward_mask(r0, torch.full((64,), 0.9), 1, generator=g)[1].float().mean()
    assert frac_low < 0.2 and frac_high > 0.8


def test_forward_mask_respects_response_mask():
    r0 = torch.randint(2, 50, (2, 10))
    resp = torch.zeros(2, 10, dtype=torch.bool)
    resp[:, 5:] = True                       # only second half eligible
    rt, masked = forward_mask(r0, torch.full((2,), 1.0), 1, response_mask=resp,
                              generator=torch.Generator().manual_seed(0))
    assert not masked[:, :5].any()
    assert masked[:, 5:].all()


def test_diffusion_loss_only_masked_positions_count():
    B, L, V = 2, 5, 10
    logits = torch.zeros(B, L, V)
    targets = torch.randint(0, V, (B, L))
    masked = torch.zeros(B, L, dtype=torch.bool)
    t = torch.full((B,), 0.5)
    assert diffusion_loss(logits, targets, masked, t).item() == 0.0  # nothing masked


def test_diffusion_loss_lower_when_confident_on_target():
    B, L, V = 2, 4, 8
    targets = torch.randint(0, V, (B, L))
    masked = torch.ones(B, L, dtype=torch.bool)
    t = torch.full((B,), 0.5)
    good = torch.zeros(B, L, V)
    good.scatter_(-1, targets.unsqueeze(-1), 10.0)        # high logit on target
    bad = torch.zeros(B, L, V)
    bad.scatter_(-1, targets.unsqueeze(-1), -10.0)        # low logit on target
    assert diffusion_loss(good, targets, masked, t) < diffusion_loss(bad, targets, masked, t)
