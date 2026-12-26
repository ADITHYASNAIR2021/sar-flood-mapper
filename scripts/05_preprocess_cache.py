"""Read each chip once and cache compact arrays (spec Section 6.9).

data/processed/{train,valid,test,bolivia}/{id}.npz : s1 (2,512,512) float16 dB w/ NaN, label int8, [s1_lee]
data/processed/weak/{id}.npz                       : s1 (+ s1_lee)

Usage: python scripts/05_preprocess_cache.py [--weak] [--lee]
"""
from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import _common  # noqa: F401
import numpy as np
import pandas as pd
from tqdm import tqdm

from floodkd.io import hand_path, load_splits, read_label, read_s1, weak_path
from floodkd.speckle import lee_filter_s1
from floodkd.utils import data_path, load_config


def _job(args: tuple) -> str:
    src_s1, src_lab, dst, lee = args
    dst = Path(dst)
    if dst.exists():
        return "skip"
    s1 = read_s1(src_s1)
    out = {"s1": s1.astype(np.float16)}
    if src_lab:
        out["label"] = read_label(src_lab)
    if lee:
        out["s1_lee"] = lee_filter_s1(s1, 7).astype(np.float16)
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_suffix(".tmp.npz")
    np.savez_compressed(tmp, **out)
    tmp.replace(dst)
    return "ok"


def main() -> None:
    ap = _common.base_parser(__doc__)
    ap.add_argument("--weak", action="store_true", help="also cache the selected weak chips")
    ap.add_argument("--lee", action="store_true", help="also store Lee-filtered S1 (F1 speckle option)")
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args()
    cfg = load_config(args.config, args.set)
    raw, proc = data_path(cfg, "raw"), data_path(cfg, "processed")
    jobs = []
    for split, ids in load_splits(data_path(cfg, "splits")).items():
        for c in ids:
            jobs.append((hand_path(raw, c, "S1Hand"), hand_path(raw, c, "LabelHand"), proc / split / f"{c}.npz", args.lee))
    if args.weak:
        for c in pd.read_csv(data_path(cfg, "weak_selected")).chip_id:
            jobs.append((weak_path(raw, c, "S1Weak"), None, proc / "weak" / f"{c}.npz", args.lee))
    with ProcessPoolExecutor(args.workers) as ex:
        res = list(tqdm(ex.map(_job, jobs, chunksize=4), total=len(jobs), desc="cache"))
    print({k: res.count(k) for k in set(res)}, "->", proc)


if __name__ == "__main__":
    main()
