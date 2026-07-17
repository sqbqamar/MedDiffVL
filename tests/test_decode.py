import pytest
from meddiffvl.decode.length_policy import LengthPolicy
from meddiffvl.decode.reliability_gate import ReliabilityGate, GateDecision


def test_length_within_bucket_bounds():
    lp = LengthPolicy()
    for q in ["closed", "single_fact", "short_desc", "detailed_desc", "counseling"]:
        lo, hi = lp.bucket_bounds(q, "cxr")
        for u in [-2.0, 0.0, 2.0]:
            L = lp.target_length(q, "cxr", u)
            assert lo <= L <= hi


def test_length_monotonic_in_uncertainty():
    lp = LengthPolicy()
    lows = lp.target_length("detailed_desc", "cxr", -3.0)
    mids = lp.target_length("detailed_desc", "cxr", 0.0)
    highs = lp.target_length("detailed_desc", "cxr", 3.0)
    assert lows <= mids <= highs


def test_length_unknown_bucket_raises():
    with pytest.raises(KeyError):
        LengthPolicy().target_length("nonsense", "cxr", 0.0)


def test_round_to_block():
    lp = LengthPolicy()
    assert lp.round_to_block(100, 64) == 128
    assert lp.round_to_block(64, 64) == 64


def test_gate_decisions_by_threshold():
    g = ReliabilityGate(alpha=0.5, tau_hi=0.78, tau_lo=0.55)
    assert g.decide(0.95, 0.95) is GateDecision.EMIT
    assert g.decide(0.65, 0.65) is GateDecision.HEDGE
    assert g.decide(0.30, 0.30) is GateDecision.ESCALATE


def test_gate_apply_text():
    g = ReliabilityGate(alpha=0.5, tau_hi=0.78, tau_lo=0.55)
    assert g.apply("It is pneumonia.", 0.95, 0.95) == "It is pneumonia."
    assert g.apply("It is pneumonia.", 0.65, 0.65).startswith("It is pneumonia.")
    assert "sufficient evidence" in g.apply("x", 0.1, 0.1)


def test_gate_invalid_thresholds():
    with pytest.raises(ValueError):
        ReliabilityGate(tau_hi=0.4, tau_lo=0.6)
