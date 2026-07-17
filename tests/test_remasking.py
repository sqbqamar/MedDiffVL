import torch
from meddiffvl.diffusion.remasking import (
    time_threshold, stability_score, adaptive_remask, low_confidence_remask)


def test_time_threshold_endpoints():
    assert abs(time_threshold(1.0) - 0.65) < 1e-9   # tau(1) = 0.65
    assert abs(time_threshold(0.0) - 0.30) < 1e-9   # tau(0) = 0.30


def test_stability_score():
    cur = torch.tensor([5, 5, 5])
    hist = [torch.tensor([5, 9, 9]), torch.tensor([5, 5, 9]), torch.tensor([5, 9, 9])]
    s = stability_score(hist, cur, K=3)
    assert abs(s[0].item() - 1.0) < 1e-6    # always agreed
    assert abs(s[1].item() - 1/3) < 1e-6    # agreed once
    assert abs(s[2].item() - 0.0) < 1e-6    # never agreed


def test_low_confidence_keeps_least_confident():
    conf = torch.tensor([0.9, 0.1, 0.5, 0.2])
    cand = torch.ones(4, dtype=torch.bool)
    keep = low_confidence_remask(conf, cand, n_keep_masked=2)
    assert keep.sum().item() == 2
    assert keep[1] and keep[3]              # the two lowest-confidence


def test_adaptive_respects_keep_count():
    conf = torch.tensor([0.1, 0.2, 0.3, 0.8, 0.85, 0.9])
    cand = torch.ones(6, dtype=torch.bool)
    cur = torch.zeros(6, dtype=torch.long)
    keep = adaptive_remask(conf, cur, [], t=1.0, candidate_mask=cand, n_keep_masked=3)
    assert keep.sum().item() == 3
    assert keep[0] and keep[1] and keep[2]   # low-conf + unstable selected


def test_adaptive_topup_by_confidence():
    # only idx0 is below tau(1)=0.65; must top up with next-lowest confidence
    conf = torch.tensor([0.1, 0.7, 0.8, 0.9, 0.95, 0.99])
    cand = torch.ones(6, dtype=torch.bool)
    cur = torch.zeros(6, dtype=torch.long)
    keep = adaptive_remask(conf, cur, [], t=1.0, candidate_mask=cand, n_keep_masked=3)
    assert keep.sum().item() == 3
    assert keep[0] and keep[1] and keep[2]   # 0 selected, then 0.7 and 0.8 topped up


def test_adaptive_stability_gates_selection():
    conf = torch.tensor([0.1, 0.1])          # both low confidence
    cur = torch.tensor([5, 5])
    hist = [torch.tensor([5, 9])] * 3        # idx0 stable, idx1 unstable
    cand = torch.ones(2, dtype=torch.bool)
    keep = adaptive_remask(conf, cur, hist, t=1.0, candidate_mask=cand, n_keep_masked=1)
    assert keep.sum().item() == 1
    assert keep[1] and not keep[0]           # stable low-conf token is committed
