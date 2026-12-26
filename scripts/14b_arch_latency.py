"""FP32 ONNX CPU latency per student architecture (latency does not depend on trained weights).

Builds each architecture with random weights, exports to ONNX (1x3x512x512) and times it with all CPU
threads (10 warm-up + 50 runs). -> results/tables/arch_latency.csv (run_id, params, lat_med_ms_allthr, ...)
"""
from __future__ import annotations

import tempfile
from pathlib import Path

import _common  # noqa: F401
import numpy as np
import onnxruntime as ort
import pandas as pd
import torch

from floodkd.models import build_student, count_params
from floodkd.utils import ROOT, load_config

ARCHS = ["FULL", "FULL_R34", "SEGFORMER_B0"]


def main() -> None:
    rows = []
    x = np.random.default_rng(0).standard_normal((1, 3, 512, 512)).astype(np.float32)
    for rid in ARCHS:
        cfg = load_config(ROOT / "configs" / "experiments" / f"{rid}.yaml")
        cfg["features"]["f2"] = False
        m = build_student(cfg).eval()
        with tempfile.TemporaryDirectory() as td:
            f = Path(td) / "m.onnx"
            torch.onnx.export(m, torch.from_numpy(x), f, opset_version=17, input_names=["sar"],
                              output_names=["logit"], dynamo=False)
            sess = ort.InferenceSession(str(f), providers=["CPUExecutionProvider"])
            for _ in range(10):
                sess.run(None, {"sar": x})
            ts = []
            import time

            for _ in range(50):
                t = time.perf_counter()
                sess.run(None, {"sar": x})
                ts.append((time.perf_counter() - t) * 1000)
        rows.append({"run_id": rid, "params": count_params(m), "lat_med_ms_allthr": float(np.median(ts)),
                     "lat_p90_ms_allthr": float(np.percentile(ts, 90))})
        print(rows[-1], flush=True)
    df = pd.DataFrame(rows)
    # architectures shared by other run ids
    alias = {"NO_F3": "FULL", "UNET_R34_SUP": "FULL_R34"}
    for a, src in alias.items():
        df = pd.concat([df, df[df.run_id == src].assign(run_id=a)], ignore_index=True)
    out = ROOT / "results" / "tables" / "arch_latency.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out, index=False)


if __name__ == "__main__":
    main()
