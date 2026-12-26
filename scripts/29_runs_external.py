"""Score trained runs (PyTorch checkpoints) outside Sen1Floods11: no-flood stress boxes (false alarms) and the unseen
2021-2026 flood boxes (IoU vs Sentinel-2), so a change such as hard negatives (FULL_NEG) is checked both ways:
fewer look-alike errors without losing real floods.

    python scripts/29_runs_external.py --runs FULL_seed0 FULL_NEG_seed0 ...

Needs the boxes from scripts/24_external_case_study.py (fetch, map) and scripts/27_stress_test.py (fetch). Every run is
applied the same way: 36 non-overlapping 512x512 tiles per 30.72 km box, water = logit > 0 (temperature does not move
the 0.5 cut), the same masks as 24 / 27 (clear Sentinel-2 pixels; JRC dry land; normal-date water from the deployed
model for the strict score). Output: results/tables/t12_runs_external.csv.
"""
from __future__ import annotations

import argparse
import importlib.util

import _common  # noqa: F401
import numpy as np
import pandas as pd
import rasterio
import torch

from floodkd.train_loop import load_trained
from floodkd.transforms import build_channels
from floodkd.utils import ROOT, load_json

OUT = ROOT / "results" / "tables" / "t12_runs_external.csv"


def _mod(name: str, file: str):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / file)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


@torch.no_grad()
def predict_box(model, cfg: dict, stats: dict, s1: np.ndarray, dev) -> np.ndarray:
    n = s1.shape[1]
    out = np.zeros((n, n), bool)
    for y in range(0, n, 512):
        for x in range(0, n, 512):
            xx, fin = build_channels(s1[:, y:y + 512, x:x + 512].astype(np.float32), stats, bool(cfg["features"]["f1"]))
            z = model(torch.from_numpy(xx)[None].to(dev)).float().cpu().numpy().reshape(512, 512)
            out[y:y + 512, x:x + 512] = (z > 0) & fin
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs", nargs="+", required=True)
    a = ap.parse_args()
    ext, st = _mod("ext", "24_external_case_study.py"), _mod("st", "27_stress_test.py")
    stats = load_json(ROOT / "data" / "stats.json")
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    boxes = {}  # load once, reuse for every run
    for s in st.SITES:
        f = st.DATA / s / "s1.tif"
        if f.exists():
            occ = rasterio.open(st.DATA / s / "occurrence.tif").read(1)
            boxes[s] = ("stress", rasterio.open(f).read(), occ)
    for e, ev in ext.EVENTS.items():
        d, r = ROOT / "data" / "external" / e, ROOT / "results" / "external" / e
        if not ev["s2"] or ev["set"] == ext.THIRD or not (d / "s2_ref.tif").exists():
            continue
        b2, b3, b4, b11, scl = rasterio.open(d / "s2_ref.tif").read()
        clear = np.isfinite(scl) & ~np.isin(scl, ext.CLOUDY) & np.isfinite(b3) & np.isfinite(b11)
        ref = ((b3 - b11) / (b3 + b11 + 1e-6) > 0) & clear
        normal = rasterio.open(r / "s1_normal_flood.tif").read(1) == 1
        boxes[e] = ("flood", rasterio.open(d / "s1_flood.tif").read(), (ref, clear, normal))
    rows = []
    for run in a.runs:
        model, cfg = load_trained(ROOT / "runs" / run, str(dev))
        model.eval()
        for name, (kind, s1, extra) in boxes.items():
            pred = predict_box(model, cfg, stats, s1, dev)
            valid = np.isfinite(s1).all(0)
            row = {"run": run, "box": name, "kind": kind}
            if kind == "stress":
                land = valid & (extra < 5) & (extra != 255)
                row["false_alarm_pct_of_dry_land"] = round(100 * float((pred & land).sum() / max(land.sum(), 1)), 3)
            else:
                ref, clear, normal = extra
                m = clear & valid
                sc = ext._scores(pred, ref, m)
                row |= {k: round(sc[k], 4) for k in ("iou", "precision", "recall")}
                row["iou_excl_normal_water"] = round(ext._scores(pred, ref, m & ~normal)["iou"], 4)
            rows.append(row)
            print(row, flush=True)
    df = pd.DataFrame(rows)
    old = pd.read_csv(OUT) if OUT.exists() else df.iloc[:0]
    done = set(zip(df.run, df.box))  # earlier rows stay, rerun ones are replaced
    df = pd.concat([old[[k not in done for k in zip(old.run, old.box)]], df], ignore_index=True)
    df.to_csv(OUT, index=False)
    print(df.pivot_table(index="box", columns="run", values=["false_alarm_pct_of_dry_land", "iou_excl_normal_water"]))
    print("->", OUT)


if __name__ == "__main__":
    main()
