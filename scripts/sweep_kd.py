"""One-factor-at-a-time KD sweep on the VALIDATION split, seed 0 (spec Section 14).

Around the defaults lambda=1, gamma=1, tau=2: lambda in {0.5, 2}, gamma in {0.5, 2}, tau in {1, 4},
plus the label-calibrated cloud variant (docs/DEVIATIONS.md D10). Writes results/tables/sweep_kd.csv
ranked by best validation water IoU. Test / Bolivia are never looked at here.

    python scripts/sweep_kd.py --jobs 3
"""
from __future__ import annotations

import argparse
import json
from concurrent.futures import ThreadPoolExecutor

import pandas as pd

from run_matrix import ROOT, run_one

# The sweep is defined around the PRE-sweep defaults, pinned here so that re-running it after the configs were
# frozen (kd.lambda = 2.0 in student_base.yaml) reproduces the same grid and never overwrites runs/FULL_seed*.
BASE = ["kd.lambda=1.0", "kd.gamma=1.0", "kd.tau=2.0", "kd.cloud_calibration=none"]
GRID = {
    "_default": [],
    "_lam0.5": ["kd.lambda=0.5"], "_lam2": ["kd.lambda=2.0"],
    "_gam0.5": ["kd.gamma=0.5"], "_gam2": ["kd.gamma=2.0"],
    "_tau1": ["kd.tau=1.0"], "_tau4": ["kd.tau=4.0"],
    "_cloudcal": ["kd.cloud_calibration=label"],
}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--jobs", type=int, default=3)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--extra", nargs="*", default=[], help="extra tag=key=val,... entries")
    args = ap.parse_args()
    grid = dict(GRID)
    for e in args.extra:
        tag, _, sets = e.partition("=")
        grid[tag] = sets.split(",")
    with ThreadPoolExecutor(args.jobs) as ex:
        list(ex.map(lambda kv: run_one("FULL", args.seed, kv[0], BASE + kv[1], False), grid.items()))
    rows = []
    for tag, sets in grid.items():
        f = ROOT / "runs" / f"FULL{tag}_seed{args.seed}" / "train_summary.json"
        if f.exists():
            s = json.loads(f.read_text())
            rows.append({"tag": tag.lstrip("_"), "overrides": " ".join(sets) or "-",
                         "best_val_water_iou": s["best_val_water_iou"], "best_epoch": s["best_epoch"]})
    df = pd.DataFrame(rows).sort_values("best_val_water_iou", ascending=False)
    out = ROOT / "results" / "tables" / "sweep_kd.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out, index=False)
    print(df.to_string(index=False))


if __name__ == "__main__":
    main()
