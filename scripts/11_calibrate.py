"""Fit temperature scaling on the VALIDATION split (spec Section 12.3) -> runs/{run}/temperature.json.

T is fitted by minimising pixel NLL over valid pixels (LBFGS on log T, 50 iters). Runs with F5 off keep T = 1
(the spec's NO_F5 ablation), but the value that *would* be fitted is stored for reference.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import _common  # noqa: F401
import numpy as np
import torch

from floodkd.train_loop import build_datasets, load_trained, predict_logits
from floodkd.uncertainty import fit_temperature
from floodkd.utils import ROOT, save_json


def calibrate(run_dir: Path, device: torch.device, max_pixels: int = 5_000_000) -> dict:
    model, cfg = load_trained(run_dir, device)
    ds = build_datasets(cfg, ("valid",))["valid"]
    logits = predict_logits(model, ds, device)
    zs, ys = [], []
    for z, it in zip(logits, ds.items):
        y = it["label"]
        v = (y != -1) & np.isfinite(it["s1"]).all(0)
        zs.append(z[v])
        ys.append(y[v])
    z = np.concatenate(zs)
    y = np.concatenate(ys).astype(np.float32)
    if len(z) > max_pixels:
        idx = np.random.default_rng(0).choice(len(z), max_pixels, replace=False)
        z, y = z[idx], y[idx]
    t_fit = fit_temperature(torch.from_numpy(z), torch.from_numpy(y))
    use = t_fit if cfg["features"]["f5"] else 1.0
    out = {"temperature": use, "fitted_temperature": t_fit, "f5": bool(cfg["features"]["f5"]),
           "n_pixels": int(len(z)), "split": "valid"}
    save_json(out, run_dir / "temperature.json")
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--run", required=True, help="run directory name under runs/")
    args = ap.parse_args()
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    res = calibrate(ROOT / "runs" / args.run, dev)
    print(args.run, res)


if __name__ == "__main__":
    main()
