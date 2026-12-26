"""Export the best student to ONNX (spec Section 15.1) -> models/onnx/student_fp32.onnx (+ fp16).

The calibration temperature T is folded into the graph (logit / T) so the ONNX output is directly the
calibrated logit; dropout is off (eval mode). Validates with onnx.checker and compares ONNX Runtime vs
PyTorch on 5 test chips (max |diff| < 1e-3).

    python scripts/12_export_onnx.py --run FULL_WEAK4K_S8_seed0
"""
from __future__ import annotations

import argparse

import _common  # noqa: F401
import numpy as np
import onnx
import onnxruntime as ort
import torch

from floodkd.train_loop import build_datasets, load_trained
from floodkd.utils import ROOT, load_json, save_json


class Calibrated(torch.nn.Module):
    def __init__(self, m: torch.nn.Module, t: float) -> None:
        super().__init__()
        self.m, self.t = m, float(t)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.m(x) / self.t


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--run", default="FULL_WEAK4K_S8_seed0")  # first app model (D37), compression study
    ap.add_argument("--out", default="models/onnx")
    ap.add_argument("--opset", type=int, default=17)
    args = ap.parse_args()
    run_dir = ROOT / "runs" / args.run
    out = ROOT / args.out
    out.mkdir(parents=True, exist_ok=True)
    model, cfg = load_trained(run_dir, "cpu")
    T = float(load_json(run_dir / "temperature.json")["temperature"]) if (run_dir / "temperature.json").exists() else 1.0
    wrapped = Calibrated(model, T).eval()
    f32 = out / "student_fp32.onnx"
    n_in = 6 if cfg["features"].get("sensor", "s1") == "s2" else 3  # the optical student reads 6 bands
    stats = load_json(ROOT / cfg["paths"]["stats"])
    torch.onnx.export(wrapped, torch.zeros(1, n_in, 512, 512), f32, opset_version=args.opset, input_names=["sar"],
                      output_names=["logit"], dynamo=False)
    onnx.checker.check_model(onnx.load(str(f32)))

    ds = build_datasets(cfg, ("test",))["test"]
    sess = ort.InferenceSession(str(f32), providers=["CPUExecutionProvider"])
    diffs = []
    for i in range(5):
        x = ds[i]["x"][None]
        with torch.no_grad():
            ref = wrapped(x).numpy()
        diffs.append(float(np.abs(sess.run(None, {"sar": x.numpy()})[0] - ref).max()))
    print(f"ONNX vs PyTorch max|diff| over 5 test chips: {max(diffs):.2e}")
    assert max(diffs) < 1e-3, "ONNX export mismatch"

    # Features model + head weights for exact, single-pass MC-dropout in the app (see uncertainty.py).
    if hasattr(model, "features") and getattr(model, "p", 0) > 0:
        class Feats(torch.nn.Module):
            def __init__(self, m: torch.nn.Module) -> None:
                super().__init__()
                self.m = m

            def forward(self, x: torch.Tensor) -> torch.Tensor:
                return self.m.features(x)

        torch.onnx.export(Feats(model).eval(), torch.zeros(1, n_in, 512, 512), out / "student_features_fp32.onnx",
                          opset_version=args.opset, input_names=["sar"], output_names=["features"], dynamo=False)
        conv = model.head_conv()
        np.savez(out / "head.npz", weight=conv.weight.detach().numpy().astype(np.float32),
                 bias=conv.bias.detach().numpy().astype(np.float32), p=np.float32(model.p), temperature=np.float32(T))

    info = {"run": args.run, "temperature_folded": T, "opset": args.opset, "max_abs_diff": max(diffs),
            "stats_version": stats.get("version"),
            "features": cfg["features"], "encoder": cfg["model"]["encoder"]}
    try:
        from onnxconverter_common import float16

        m16 = float16.convert_float_to_float16(onnx.load(str(f32)), keep_io_types=True)
        onnx.save(m16, str(out / "student_fp16.onnx"))
        info["fp16"] = True
    except Exception as e:  # noqa: BLE001
        print("FP16 conversion skipped:", e)
        info["fp16"] = False
    save_json(info, out / "export_info.json")
    # Ship the normalisation statistics next to the model so the app is self-contained.
    save_json(stats, out / "stats.json")
    print("->", out)


if __name__ == "__main__":
    main()
