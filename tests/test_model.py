import pytest
import torch

from floodkd.models import build_student, count_params, set_mc_dropout

BASE = {"model": {"arch": "unet", "encoder": "tu-mobilenetv3_large_100", "dropout": 0.1},
        "features": {"f2": False, "f5": True}}


@pytest.mark.parametrize("encoder", ["tu-mobilenetv3_large_100", "resnet34"])
def test_forward_shape(encoder):
    cfg = {"model": dict(BASE["model"], encoder=encoder), "features": BASE["features"]}
    m = build_student(cfg).eval()
    with torch.no_grad():
        out = m(torch.randn(1, 3, 512, 512))
    assert out.shape == (1, 1, 512, 512)
    print(encoder, "params", count_params(m))


def test_dropout_only_in_mc_mode():
    torch.manual_seed(0)
    m = build_student(BASE).eval()
    x = torch.randn(1, 3, 128, 128)
    with torch.no_grad():
        a, b = m(x), m(x)
        assert torch.equal(a, b)  # deterministic in eval
        set_mc_dropout(m, True)
        c, d = m(x), m(x)
        assert not torch.equal(c, d)  # stochastic in MC mode
        set_mc_dropout(m, False)
        assert torch.equal(m(x), a)


def test_no_dropout_when_f5_off():
    cfg = {"model": BASE["model"], "features": {"f2": False, "f5": False}}
    m = build_student(cfg).eval()
    set_mc_dropout(m, True)
    x = torch.randn(1, 3, 64, 64)
    with torch.no_grad():
        assert torch.equal(m(x), m(x))
