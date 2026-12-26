import torch

from floodkd.losses import focal, kd_loss, masked_bce, soft_dice, supervised_loss


def _data(seed=0):
    g = torch.Generator().manual_seed(seed)
    y = (torch.rand(2, 16, 16, generator=g) > 0.7).long()
    z = torch.randn(2, 1, 16, 16, generator=g)
    m = torch.rand(2, 16, 16, generator=g) > 0.2
    return z, y, m


def test_dice_zero_for_perfect():
    _, y, m = _data()
    z = (y.float() * 2 - 1)[:, None] * 50
    assert soft_dice(z, y, m).item() < 1e-4


def test_focal_nonneg():
    z, y, m = _data()
    assert focal(z, y, m).item() >= 0


def test_masked_pixels_do_not_matter():
    z, y, m = _data()
    y2 = y.clone()
    y2[~m] = 1 - y2[~m]
    z2 = z.clone()
    z2[:, 0][~m] = 99.0
    for f4 in (True, False):
        a = supervised_loss(z, y, m, f4)
        b = supervised_loss(z2, y2, m, f4)
        assert torch.allclose(a, b, atol=1e-6)


def test_kd_zero_when_student_equals_teacher():
    g = torch.Generator().manual_seed(1)
    p_t = torch.rand(2, 16, 16, generator=g).clamp(1 / 255, 254 / 255)
    z_s = (torch.log(p_t) - torch.log1p(-p_t))[:, None]
    w = torch.rand(2, 16, 16, generator=g)
    m = torch.ones(2, 16, 16, dtype=torch.bool)
    assert abs(kd_loss(z_s, p_t, w, m, tau=2.0).item()) < 1e-5


def test_kd_zero_weight_zero_contribution():
    z, _, _ = _data()
    p_t = torch.rand(2, 16, 16)
    w = torch.rand(2, 16, 16)
    m = torch.ones(2, 16, 16, dtype=torch.bool)
    w_half = w.clone()
    w_half[1] = 0
    z_mod = z.clone()
    z_mod[1] = -z_mod[1] * 10  # change sample 1 arbitrarily
    assert torch.allclose(kd_loss(z, p_t, w_half, m), kd_loss(z_mod, p_t, w_half, m), atol=1e-6)
    assert kd_loss(z, p_t, torch.zeros_like(w), m).item() == 0.0


def test_bce_matches_torch():
    z, y, _ = _data()
    m = torch.ones_like(y, dtype=torch.bool)
    ref = torch.nn.functional.binary_cross_entropy_with_logits(z[:, 0], y.float())
    assert torch.allclose(masked_bce(z, y, m), ref, atol=1e-6)
