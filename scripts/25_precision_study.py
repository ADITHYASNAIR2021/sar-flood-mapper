"""Numeric precision study for the deployed student (follow-up): FP32 / FP16 / INT16 / INT8 / FP8.

    python scripts/25_precision_study.py

Same exported model (models/onnx, run from export_info.json), same evaluator. ONNX Runtime CPU variants:
  FP32, FP16 (from 12_export_onnx.py), INT8 (13_quantize_int8.py, chosen recipe), INT16 (built here: QDQ, QInt16
  activations + per-channel QInt16 weights, MinMax calibration on 64 TRAIN chips).
FP8 has no CPU kernels in ONNX Runtime, so it is *simulated* in PyTorch: weights (per output channel) and conv inputs
(per tensor, dynamic) are rounded through torch.float8_e4m3fn / float8_e5m2 with an amax/max-representable scale.
That measures FP8's accuracy cost only; it says nothing about speed. Writes results/tables/t10_precision.csv.
"""
from __future__ import annotations

import time

import _common  # noqa: F401
import numpy as np
import onnxruntime as ort
import pandas as pd
import torch
from onnxruntime.quantization import CalibrationMethod, QuantFormat, QuantType, quantize_static

from floodkd.evaluation import evaluate_predictions
from floodkd.train_loop import build_datasets, load_trained
from floodkd.utils import ROOT, load_config, load_json

SPLITS = ("valid", "test", "bolivia")
D = ROOT / "models" / "onnx"


def scores(probs, ds) -> dict:
    res, _ = evaluate_predictions(probs, [it["label"] for it in ds.items], [it["s1"] for it in ds.items], ds.ids,
                                  n_boot=0)
    return {"iou": res["water_iou"], "ece": res["ece"]}


def onnx_row(name: str, path, ds_all) -> dict:
    row = {"precision": name, "runtime": "ONNX Runtime CPU", "file_mb": path.stat().st_size / 2**20}
    sess = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
    for s in SPLITS:
        ds = ds_all[s]
        probs = [1 / (1 + np.exp(-sess.run(None, {"sar": ds[i]["x"][None].numpy()})[0][0, 0])) for i in range(len(ds))]
        for k, v in scores(probs, ds).items():
            row[f"{s}_{k}"] = v
    for thr, tag in ((1, "1thr"), (None, "allthr")):
        so = ort.SessionOptions()
        if thr:
            so.intra_op_num_threads, so.inter_op_num_threads = thr, 1
        sess = ort.InferenceSession(str(path), so, providers=["CPUExecutionProvider"])
        x = np.random.default_rng(0).standard_normal((1, 3, 512, 512)).astype(np.float32)
        for _ in range(3):
            sess.run(None, {"sar": x})
        ts = []
        for _ in range(15):
            t = time.perf_counter()
            sess.run(None, {"sar": x})
            ts.append((time.perf_counter() - t) * 1000)
        row[f"latency_ms_{tag}"] = float(np.median(ts))
    print({k: (round(v, 4) if isinstance(v, float) else v) for k, v in row.items()}, flush=True)
    return row


class Reader:
    def __init__(self, ds, n: int = 64) -> None:
        idx = np.random.default_rng(0).choice(len(ds.ids), min(n, len(ds.ids)), replace=False)
        self.items, self.i = [ds[int(i)]["x"][None].numpy() for i in idx], 0

    def get_next(self):
        if self.i >= len(self.items):
            return None
        self.i += 1
        return {"sar": self.items[self.i - 1]}

    def rewind(self) -> None:
        self.i = 0


def fp8_round(t: torch.Tensor, dtype: torch.dtype, dim: int | None = None) -> torch.Tensor:
    fmax = torch.finfo(dtype).max
    amax = t.abs().amax(dim=[d for d in range(t.dim()) if d != dim], keepdim=True) if dim is not None else t.abs().max()
    s = (amax / fmax).clamp_min(1e-12)
    return (t / s).to(dtype).to(t.dtype) * s


@torch.no_grad()
def fp8_row(name: str, dtype: torch.dtype, run_dir, ds_all) -> dict:
    model, _ = load_trained(run_dir, "cpu")
    T = float(load_json(run_dir / "temperature.json")["temperature"])
    hooks = []
    for m in model.modules():
        if isinstance(m, torch.nn.Conv2d):
            m.weight.copy_(fp8_round(m.weight, dtype, dim=0))
            hooks.append(m.register_forward_pre_hook(lambda mod, inp: (fp8_round(inp[0], dtype),)))
    row = {"precision": name, "runtime": "simulated (PyTorch)", "file_mb": np.nan}
    for s in SPLITS:
        ds = ds_all[s]
        probs = [torch.sigmoid(model(ds[i]["x"][None]) / T)[0, 0].numpy() for i in range(len(ds))]
        for k, v in scores(probs, ds).items():
            row[f"{s}_{k}"] = v
    n = sum(p.numel() for p in model.parameters())
    row["file_mb"] = n / 2**20  # 1 byte per weight (+ scales, ignored)
    for h in hooks:
        h.remove()
    print({k: (round(v, 4) if isinstance(v, float) else v) for k, v in row.items()}, flush=True)
    return row


def main() -> None:
    torch.set_num_threads(8)
    run = load_json(D / "export_info.json")["run"]
    run_dir = ROOT / "runs" / run
    cfg = load_config(run_dir / "config.yaml")
    ds_all = build_datasets(cfg, SPLITS)
    from floodkd.dataset import HandDataset
    from floodkd.io import load_splits
    from floodkd.utils import data_path

    train = HandDataset("train", cfg, load_json(data_path(cfg, "stats")), load_splits(data_path(cfg, "splits"))["train"],
                        data_path(cfg, "processed"), None, train=False)  # calibration chips: TRAIN only, no augmentation
    int16 = D / "student_int16.onnx"
    if not int16.exists():
        quantize_static(str(D / "student_prep.onnx"), str(int16), Reader(train), quant_format=QuantFormat.QDQ,
                        per_channel=True, activation_type=QuantType.QInt16, weight_type=QuantType.QInt16,
                        calibrate_method=CalibrationMethod.MinMax,
                        extra_options={"ActivationSymmetric": True, "WeightSymmetric": True})
    rows = [onnx_row(n, D / f"student_{f}.onnx", ds_all)
            for n, f in (("FP32", "fp32"), ("FP16", "fp16"), ("INT16", "int16"), ("INT8 (deployed)", "int8"))]
    rows += [fp8_row("FP8 E4M3", torch.float8_e4m3fn, run_dir, ds_all),
             fp8_row("FP8 E5M2", torch.float8_e5m2, run_dir, ds_all)]
    df = pd.DataFrame(rows)
    df.insert(1, "run", run)
    df.to_csv(ROOT / "results" / "tables" / "t10_precision.csv", index=False)
    print(df.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
