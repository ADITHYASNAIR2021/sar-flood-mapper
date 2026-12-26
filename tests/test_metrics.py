import numpy as np

from floodkd.metrics import CalibrationAccumulator, Confusion, auroc, ece_from_arrays, summary


def test_iou_f1_4x4():
    y = np.array([[1, 1, 0, 0], [1, 1, 0, 0], [0, 0, 0, 0], [-1, -1, 0, 0]])
    pred = np.array([[1, 0, 0, 0], [1, 1, 1, 0], [0, 0, 0, 0], [1, 1, 0, 0]], bool)
    valid = y != -1
    c = Confusion()
    c.update(pred, y == 1, valid)
    s = summary(c)
    # TP=3, FP=1, FN=1 (the -1 row is ignored)
    assert (s["tp"], s["fp"], s["fn"]) == (3, 1, 1)
    assert abs(s["water_iou"] - 3 / 5) < 1e-9
    assert abs(s["f1"] - 0.75) < 1e-9


def test_empty_chip_iou_is_one():
    c = Confusion()
    c.update(np.zeros((4, 4), bool), np.zeros((4, 4), bool), np.ones((4, 4), bool))
    assert summary(c)["chip_mean_iou"] == 1.0


def test_ece_perfect_calibration():
    rng = np.random.default_rng(0)
    p = rng.uniform(0, 1, 2_000_000)
    y = rng.uniform(0, 1, p.size) < p
    assert ece_from_arrays(p, y, 15) < 0.005


def test_ece_overconfident():
    p = np.full(10000, 0.99)
    y = np.zeros(10000, bool)
    y[:5000] = True
    assert abs(ece_from_arrays(p, y) - 0.49) < 1e-6


def test_calibration_accumulator_brier():
    acc = CalibrationAccumulator()
    acc.update(np.array([1.0, 0.0]), np.array([1, 0]), np.array([True, True]))
    assert acc.summary()["brier"] == 0.0


def test_auroc():
    assert auroc(np.array([0.1, 0.2, 0.8, 0.9]), np.array([0, 0, 1, 1])) == 1.0
    assert abs(auroc(np.array([0.5, 0.5]), np.array([0, 1])) - 0.5) < 1e-9
