import numpy as np
from meddiffvl.eval.calibration import expected_calibration_error, reliability_bins
from meddiffvl.eval.metrics import (
    rep_n, rep4, closed_form_accuracy, open_form_recall)


def test_ece_perfectly_calibrated_is_zero():
    conf = np.array([1.0, 1.0, 0.0, 0.0])
    correct = np.array([1, 1, 0, 0])
    assert expected_calibration_error(conf, correct) == 0.0


def test_ece_known_value():
    # all confidence 0.9, half correct -> single bin gap |0.5 - 0.9| = 0.4
    conf = np.full(10, 0.9)
    correct = np.array([1, 1, 1, 1, 1, 0, 0, 0, 0, 0])
    assert abs(expected_calibration_error(conf, correct) - 0.4) < 1e-9


def test_reliability_bins_counts_sum_to_n():
    conf = np.random.RandomState(0).rand(100)
    correct = (np.random.RandomState(1).rand(100) > 0.5).astype(int)
    rb = reliability_bins(conf, correct, n_bins=10)
    assert rb.bin_count.sum() == 100


def test_rep4_detects_repetition():
    assert rep4("the the the the the the the the") > 0.5
    assert rep4("a clear chest radiograph without focal consolidation") == 0.0


def test_rep_n_short_sequence():
    assert rep_n(["a", "b"], n=4) == 0.0


def test_closed_form_accuracy():
    preds = ["The answer is yes.", "no, absent", "it is pneumonia"]
    refs = ["yes", "no", "edema"]
    acc = closed_form_accuracy(preds, refs)
    assert abs(acc - 2 / 3) < 1e-9          # first two match, third does not


def test_open_form_recall():
    preds = ["heart and lungs are visible"]
    refs = ["heart lungs kidney"]
    # 2 of 3 reference tokens present
    assert abs(open_form_recall(preds, refs) - 2 / 3) < 1e-9
