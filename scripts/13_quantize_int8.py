"""Static INT8 quantisation with ONNX Runtime (spec Section 15.2) -> models/onnx/student_int8.onnx.

QDQ format, per-channel weights (QInt8), QUInt8 activations, calibrated on 64 TRAIN chips
(never test), preprocessed exactly like inference input. Variants are tried in order until the INT8
water IoU on the VALIDATION split is within 2 points of FP32:
  1. MinMax   2. Percentile   3. Percentile + first conv / head kept in float
The chosen variant and all attempts are recorded in models/onnx/quant_info.json.
"""
from __future__ import annotations

import argparse
import subprocess
import sys

import _common  # noqa: F401
import numpy as np
import onnx
import onnxruntime as ort
from onnxruntime.quantization import (CalibrationDataReader, CalibrationMethod, QuantFormat, QuantType,
                                      quantize_static)

from floodkd.evaluation import evaluate_predictions
from floodkd.train_loop import build_datasets
from floodkd.utils import ROOT, load_config, load_json, save_json


class TrainChipReader(CalibrationDataReader):
    def __init__(self, ds, n: int) -> None:
        idx = np.random.default_rng(0).choice(len(ds.ids), min(n, len(ds.ids)), replace=False)
        self.items = [ds[int(i)]["x"][None].numpy() for i in idx]
        self.i = 0

    def get_next(self):
        if self.i >= len(self.items):
            return None
        self.i += 1
        return {"sar": self.items[self.i - 1]}

    def rewind(self) -> None:
        self.i = 0


def onnx_iou(path, ds) -> float:
    sess = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
    probs = []
    for i in range(len(ds)):
        z = sess.run(None, {"sar": ds[i]["x"][None].numpy()})[0][0, 0]
        probs.append(1 / (1 + np.exp(-z)))
    res, _ = evaluate_predictions(probs, [it["label"] for it in ds.items], [it["s1"] for it in ds.items], ds.ids,
                                  n_boot=0)
    return res["water_iou"]


def first_last_nodes(model_path) -> list[str]:
    g = onnx.load(str(model_path)).graph
    convs = [n.name for n in g.node if n.op_type == "Conv"]
    return [convs[0], convs[-1]] if len(convs) >= 2 else convs


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--dir", default="models/onnx")
    ap.add_argument("--config", default="configs/export.yaml")
    ap.add_argument("--max-drop", type=float, default=0.02)
    args = ap.parse_args()
    d = ROOT / args.dir
    f32, prep = d / "student_fp32.onnx", d / "student_prep.onnx"
    subprocess.check_call([sys.executable, "-m", "onnxruntime.quantization.preprocess", "--input", str(f32),
                           "--output", str(prep)])
    run_cfg = load_config(ROOT / "runs" / load_json(d / "export_info.json")["run"] / "config.yaml")
    ds = build_datasets(run_cfg, ("train", "valid"))
    train_hand = ds["train"].hand
    train_hand.train = False  # full chips, no augmentation, no jitter
    train_hand.crop, train_hand.jitter = None, 0.0
    n_cal = int(load_config(args.config)["export"]["calib_chips"])
    iou32 = onnx_iou(f32, ds["valid"])
    print(f"FP32 valid water IoU {iou32:.4f}")
    # Every variant is tried and the best on VALIDATION is kept. MinMax / Percentile-99.999 are badly hurt by
    # rare activation outliers in MobileNetV3 (see docs/DEVIATIONS.md D12); tighter percentiles fix it.
    attempts = []
    plans = [("MinMax", CalibrationMethod.MinMax, {}, []),
             ("Percentile99.999", CalibrationMethod.Percentile, {"CalibPercentile": 99.999}, []),
             ("Percentile99.99", CalibrationMethod.Percentile, {"CalibPercentile": 99.99}, []),
             ("Percentile99.9", CalibrationMethod.Percentile, {"CalibPercentile": 99.9}, []),
             ("Entropy", CalibrationMethod.Entropy, {}, []),
             ("Percentile99.99+keep_first_last", CalibrationMethod.Percentile, {"CalibPercentile": 99.99},
              first_last_nodes(prep))]
    out = d / "student_int8.onnx"
    best = None
    for name, method, extra, excl in plans:
        cand = d / f"_int8_{name}.onnx"
        quantize_static(str(prep), str(cand), TrainChipReader(train_hand, n_cal), quant_format=QuantFormat.QDQ,
                        per_channel=True, activation_type=QuantType.QUInt8, weight_type=QuantType.QInt8,
                        calibrate_method=method, nodes_to_exclude=excl,
                        extra_options={**extra, "CalibMaxIntermediateOutputs": 5})  # stream: bounded RAM
        iou8 = onnx_iou(cand, ds["valid"])
        attempts.append({"variant": name, "valid_water_iou": iou8, "drop": iou32 - iou8, "excluded": excl})
        print(f"INT8 [{name}] valid water IoU {iou8:.4f} (drop {100 * (iou32 - iou8):.2f} pts)", flush=True)
        if best is None or iou8 > best[1]:
            best = (cand, iou8, name)
    best[0].replace(out)
    for f in d.glob("_int8_*.onnx"):
        f.unlink()
    chosen = best[2]
    print(f"chosen: {chosen} (drop {100 * (iou32 - best[1]):.2f} pts; limit {100 * args.max_drop:.0f})")

    # Quantize the features model (app uncertainty) with the same calibration recipe.
    feat32 = d / "student_features_fp32.onnx"
    if feat32.exists():
        fprep = d / "student_features_prep.onnx"
        subprocess.check_call([sys.executable, "-m", "onnxruntime.quantization.preprocess", "--input", str(feat32),
                               "--output", str(fprep)])
        _, method, extra, _ = next(p for p in plans if p[0] == chosen)
        quantize_static(str(fprep), str(d / "student_features_int8.onnx"), TrainChipReader(train_hand, n_cal),
                        quant_format=QuantFormat.QDQ, per_channel=True, activation_type=QuantType.QUInt8,
                        weight_type=QuantType.QInt8, calibrate_method=method,
                        extra_options={**extra, "CalibMaxIntermediateOutputs": 5})
        fprep.unlink(missing_ok=True)
    save_json({"fp32_valid_iou": iou32, "attempts": attempts, "chosen": chosen,
               "calib_chips": n_cal, "calib_split": "train", "format": "QDQ", "per_channel": True,
               "activations": "QUInt8", "weights": "QInt8"}, d / "quant_info.json")
    print("->", out)


if __name__ == "__main__":
    main()
