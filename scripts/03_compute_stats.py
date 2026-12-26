"""Normalisation statistics from the TRAIN split only (spec Section 6.8) -> data/stats.json.

For VV, VH and VV-VH (dB): 1st/99th percentiles over valid pixels (clip range), then mean/std after clipping.
Percentiles are computed exactly on all train pixels (252 chips x 262k px fits in RAM).
"""
from __future__ import annotations

import _common  # noqa: F401
import numpy as np
from tqdm import tqdm

from floodkd.io import hand_path, load_splits, read_s1
from floodkd.utils import data_path, load_config, save_json

VERSION = 1


def main() -> None:
    args = _common.base_parser(__doc__).parse_args()
    cfg = load_config(args.config, args.set)
    raw = data_path(cfg, "raw")
    train = load_splits(data_path(cfg, "splits"))["train"]
    vv_all, vh_all = [], []
    for cid in tqdm(train, desc="stats"):
        s1 = read_s1(hand_path(raw, cid, "S1Hand"))
        ok = np.isfinite(s1).all(0)
        vv_all.append(s1[0][ok])
        vh_all.append(s1[1][ok])
    vv = np.concatenate(vv_all)
    vh = np.concatenate(vh_all)
    stats = {"version": VERSION, "split": "train", "n_chips": len(train), "n_pixels": int(vv.size)}
    for name, a in (("VV", vv), ("VH", vh), ("VV-VH", vv - vh)):
        p1, p99 = np.percentile(a, [1, 99])
        c = np.clip(a, p1, p99)
        stats[name] = {"p1": float(p1), "p99": float(p99), "mean": float(c.mean()), "std": float(c.std())}
        print(name, stats[name])
    save_json(stats, data_path(cfg, "stats"))
    print("->", data_path(cfg, "stats"))


if __name__ == "__main__":
    main()
