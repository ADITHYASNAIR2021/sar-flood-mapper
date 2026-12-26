import numpy as np
import torch

from floodkd.ensemble import D4, apply_view, invert_view, iou_vs_threshold, tta_prob, tune_threshold
from floodkd.semi import agreement_weight, consistency_loss, ema_update, make_ema, sigmoid_rampup


def test_views_invert_exactly():
    x = torch.randn(2, 3, 16, 16)
    for k, f in D4:
        assert torch.equal(invert_view(apply_view(x, k, f), k, f), x)


def test_tta_of_equivariant_model_equals_single_view():
    model = torch.nn.Conv2d(3, 1, 1)  # pointwise -> D4-equivariant, so TTA must not change the output
    x = torch.randn(2, 3, 16, 16)
    single = tta_prob(model, x, 1.5, 1, amp=False)
    assert torch.allclose(tta_prob(model, x, 1.5, 8, amp=False), single, atol=1e-6)


def test_iou_vs_threshold_matches_brute_force():
    rng = np.random.default_rng(0)
    probs = [rng.random((8, 8)).astype(np.float32) for _ in range(3)]
    labels = [rng.integers(-1, 2, (8, 8)).astype(np.int8) for _ in range(3)]
    s1s = [np.zeros((2, 8, 8), np.float32) for _ in range(3)]
    for t in (0.3, 0.5, 0.62):
        tp = fp = fn = 0
        for p, y in zip(probs, labels):
            v, pr, w = y != -1, p >= t, y == 1
            tp += (pr & w & v).sum()
            fp += (pr & ~w & v).sum()
            fn += (~pr & w & v).sum()
        assert np.isclose(iou_vs_threshold(probs, labels, s1s, np.array([t]))[0], tp / (tp + fp + fn))
    thr, best = tune_threshold(probs, labels, s1s)
    assert 0.3 <= thr <= 0.7 and 0 <= best <= 1


def test_ema_update_and_consistency():
    model = torch.nn.Conv2d(3, 1, 1)
    ema = make_ema(model)
    assert not any(p.requires_grad for p in ema.parameters())
    with torch.no_grad():
        model.weight.add_(1.0)
    before = ema.weight.clone()
    ema_update(ema, model, 0.9)
    assert torch.allclose(ema.weight, 0.9 * before + 0.1 * model.weight)
    z = torch.randn(2, 1, 4, 4)
    mask = torch.ones(2, 4, 4, dtype=torch.bool)
    assert consistency_loss(z, z, mask).item() == 0.0
    assert consistency_loss(z, z + 1, mask).item() > 0


def test_rampup_and_agreement():
    assert sigmoid_rampup(0, 10) < 0.01 and sigmoid_rampup(10, 10) == 1.0 and sigmoid_rampup(5, 0) == 1.0
    w = torch.ones(1, 2, 2)
    p_t = torch.tensor([[[1.0, 0.0], [0.5, 1.0]]])
    z_e = torch.tensor([[[[20.0, 20.0], [0.0, -20.0]]]])  # EMA probs ~ 1, 1, 0.5, 0
    a = agreement_weight(w, p_t, z_e)
    assert torch.allclose(a, torch.tensor([[[1.0, 0.0], [1.0, 0.0]]]), atol=1e-6)


def test_aux_channels_shapes_and_ranges():
    from floodkd.transforms import aux_channels

    yy, xx = np.mgrid[0:128, 0:128].astype(np.float32)
    dem = 100 + 0.5 * xx  # tilted plane: slope ~ 2.9 deg, height above local low grows with x
    occ = np.zeros((128, 128), np.uint8)
    occ[:, :10] = 100
    a = aux_channels(dem, occ, ["occ", "hand", "slope"]).astype(np.float32)
    assert a.shape == (3, 128, 128)
    assert a.min() >= -1.0 and a.max() <= 1.0
    assert np.allclose(a[0][:, :10], 1.0) and np.allclose(a[0][:, 20:], -1.0)
    assert a[1][:, 100].mean() > a[1][:, 5].mean()
    assert abs(float(np.degrees(np.arctan(0.05)) / 15 - 1) - float(a[2][64, 64])) < 0.02
