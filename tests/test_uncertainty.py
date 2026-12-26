import torch
import torch.nn.functional as F

from floodkd.models import build_student
from floodkd.uncertainty import channel_contributions, fit_temperature, mc_dropout_predict

CFG = {"model": {"arch": "unet", "encoder": "tu-mobilenetv3_large_100", "dropout": 0.1},
       "features": {"f2": False, "f5": True}}


def test_channel_decomposition_is_exact():
    torch.manual_seed(0)
    m = build_student(CFG).eval()
    x = torch.randn(2, 3, 64, 64)
    with torch.no_grad():
        f = m.features(x)
        k, b = channel_contributions(f, m.head_conv())
        full = m(x)
        assert torch.allclose(k.sum(1, keepdim=True) + b.view(1, -1, 1, 1), full, atol=1e-4)
        # one explicit channel-dropout mask
        mask = (torch.rand(2, f.shape[1]) > 0.1).float() / 0.9
        ref = m.base.segmentation_head(f * mask[:, :, None, None])
        fast = torch.einsum("bc,bchw->bhw", mask, k)[:, None] + b.view(1, -1, 1, 1)
        assert torch.allclose(ref, fast, atol=1e-4)


def test_fast_mc_matches_slow_mc_in_distribution():
    torch.manual_seed(0)
    m = build_student(CFG).eval()
    x = torch.randn(1, 3, 64, 64)
    mean_fast, ent_fast = mc_dropout_predict(m, x, n=400, amp=False)
    # slow reference: full stochastic passes through F.dropout2d
    from floodkd.models import set_mc_dropout

    set_mc_dropout(m, True)
    with torch.no_grad():
        slow = torch.stack([torch.sigmoid(m(x)) for _ in range(400)]).mean(0)
    set_mc_dropout(m, False)
    assert (mean_fast - slow).abs().mean() < 0.01
    assert ent_fast.max() <= torch.log(torch.tensor(2.0)) + 1e-6


def test_temperature_recovers_scale():
    torch.manual_seed(0)
    z_true = torch.randn(200_000) * 3
    y = (torch.rand_like(z_true) < torch.sigmoid(z_true)).float()
    t = fit_temperature(z_true * 2.5, y)  # over-confident logits by factor 2.5
    assert abs(t - 2.5) < 0.1
    assert F.binary_cross_entropy_with_logits(z_true * 2.5 / t, y) < F.binary_cross_entropy_with_logits(z_true * 2.5, y)
