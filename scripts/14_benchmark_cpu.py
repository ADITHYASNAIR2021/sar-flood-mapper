"""CPU benchmark + accuracy of FP32 / FP16 / INT8 ONNX models (spec Section 15.3).

ONNX Runtime CPU provider, 1 thread and all threads; 10 warm-up + 100 timed runs on 1x3x512x512.
Also scores each model on test and Bolivia (water IoU, ECE) with the shared evaluator.
-> results/tables/compression.csv and models/onnx/benchmark.json
"""
from __future__ import annotations

import argparse
import os
import platform
import time

import _common  # noqa: F401
import numpy as np
import onnxruntime as ort
import pandas as pd

from floodkd.evaluation import evaluate_predictions
from floodkd.train_loop import build_datasets
from floodkd.utils import ROOT, load_config, load_json, save_json


def cpu_name() -> str:
    try:
        import subprocess

        if platform.system() == "Windows":
            out = subprocess.check_output(["powershell", "-NoProfile", "-Command",
                                           "(Get-CimInstance Win32_Processor).Name"], text=True)
            return out.strip()
    except Exception:  # noqa: BLE001
        pass
    return platform.processor()


def ram_gb() -> float | None:
    try:
        import psutil

        return round(psutil.virtual_memory().total / 2**30, 1)
    except Exception:  # noqa: BLE001
        return None


def session(path, threads: int | None) -> ort.InferenceSession:
    so = ort.SessionOptions()
    if threads:
        so.intra_op_num_threads = threads
        so.inter_op_num_threads = 1
    so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    return ort.InferenceSession(str(path), so, providers=["CPUExecutionProvider"])


def latency(sess: ort.InferenceSession, warm: int, runs: int) -> tuple[float, float]:
    x = np.random.default_rng(0).standard_normal((1, 3, 512, 512)).astype(np.float32)
    for _ in range(warm):
        sess.run(None, {"sar": x})
    ts = []
    for _ in range(runs):
        t = time.perf_counter()
        sess.run(None, {"sar": x})
        ts.append((time.perf_counter() - t) * 1000)
    return float(np.median(ts)), float(np.percentile(ts, 90))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--dir", default="models/onnx")
    ap.add_argument("--config", default="configs/export.yaml")
    args = ap.parse_args()
    d = ROOT / args.dir
    ecfg = load_config(args.config)
    run_cfg = load_config(ROOT / "runs" / load_json(d / "export_info.json")["run"] / "config.yaml")
    ds = build_datasets(run_cfg, ("test", "bolivia"))
    hw = {"cpu": cpu_name(), "logical_cores": os.cpu_count(), "ram_gb": ram_gb(), "os": platform.platform(),
          "onnxruntime": ort.__version__}
    print(hw)
    rows = []
    params = None
    for prec in ("fp32", "fp16", "int8"):
        f = d / f"student_{prec}.onnx"
        if not f.exists():
            continue
        row = {"precision": prec.upper(), "file_mb": f.stat().st_size / 2**20}
        for split in ("test", "bolivia"):
            sess = session(f, None)
            probs = [1 / (1 + np.exp(-sess.run(None, {"sar": ds[split][i]["x"][None].numpy()})[0][0, 0]))
                     for i in range(len(ds[split]))]
            res, _ = evaluate_predictions(probs, [it["label"] for it in ds[split].items],
                                          [it["s1"] for it in ds[split].items], ds[split].ids, n_boot=0)
            row[f"{split}_water_iou"] = res["water_iou"]
            row[f"{split}_ece"] = res["ece"]
        for thr, name in ((1, "1thr"), (None, "allthr")):
            med, p90 = latency(session(f, thr), int(ecfg["bench"]["warmup"]), int(ecfg["bench"]["runs"]))
            row[f"lat_med_ms_{name}"], row[f"lat_p90_ms_{name}"] = med, p90
        if params is None:
            import onnx
            from onnx import numpy_helper

            params = int(sum(numpy_helper.to_array(t).size for t in onnx.load(str(f)).graph.initializer))
        row["params"] = params
        rows.append(row)
        print(row)
    df = pd.DataFrame(rows)
    (ROOT / "results" / "tables").mkdir(parents=True, exist_ok=True)
    df.to_csv(ROOT / "results" / "tables" / "compression.csv", index=False)
    save_json({"hardware": hw, "rows": rows}, d / "benchmark.json")
    print(df.to_string(index=False))


if __name__ == "__main__":
    main()
