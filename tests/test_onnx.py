import numpy as np
import pytest
import torch

from floodkd.models import build_student

ort = pytest.importorskip("onnxruntime")


def test_onnx_matches_pytorch(tmp_path):
    cfg = {"model": {"arch": "unet", "encoder": "tu-mobilenetv3_large_100", "dropout": 0.1},
           "features": {"f2": False, "f5": True}}
    torch.manual_seed(0)
    m = build_student(cfg).eval()
    x = torch.randn(1, 3, 256, 256)
    f = tmp_path / "m.onnx"
    torch.onnx.export(m, x, f, opset_version=17, input_names=["sar"], output_names=["logit"], dynamo=False)
    sess = ort.InferenceSession(str(f), providers=["CPUExecutionProvider"])
    out = sess.run(None, {"sar": x.numpy()})[0]
    with torch.no_grad():
        ref = m(x).numpy()
    assert np.abs(out - ref).max() < 1e-3
