"""Follow-up Tier 2, two-step distillation: build a SAR teacher from trained SAR students.

The optical teacher was already distilled into larger SAR students (FULL_R34, ResNet-34, 3 seeds). Their calibrated,
D4-averaged seed ensemble becomes the teacher for the small student: SAR -> SAR distillation, so the student imitates
something it can actually see, and the teacher is valid under clouds (cloud = 0, valid = finite S1).
Writes data/teacher_sar/{id}.npz in the same format as data/teacher (train + weak chips only; never valid / test).

    python scripts/23_sar_teacher.py --runs FULL_R34_seed0 FULL_R34_seed1 FULL_R34_seed2 \
        --weak-list data/splits/weak_pool_after_filter.csv
"""
from __future__ import annotations

import argparse

import _common  # noqa: F401
import numpy as np
import pandas as pd
import torch
from tqdm import tqdm

from floodkd.ensemble import tta_prob
from floodkd.io import load_splits
from floodkd.train_loop import load_trained
from floodkd.transforms import build_channels
from floodkd.utils import ROOT, load_json


def u8(a: np.ndarray) -> np.ndarray:
    return np.round(np.clip(a, 0, 1) * 255).astype(np.uint8)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs", nargs="+", required=True)
    ap.add_argument("--weak-list", default="data/splits/weak_selected.csv")
    ap.add_argument("--views", type=int, default=8)
    ap.add_argument("--out", default="data/teacher_sar")
    args = ap.parse_args()
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    models = []
    for r in args.runs:
        m, cfg = load_trained(ROOT / "runs" / r, dev)
        models.append((m, float(load_json(ROOT / "runs" / r / "temperature.json")["temperature"])))
    f1 = bool(cfg["features"]["f1"])
    stats = load_json(ROOT / "data" / "stats.json")
    proc, out = ROOT / "data" / "processed", ROOT / args.out
    out.mkdir(parents=True, exist_ok=True)
    jobs = [(c, proc / "train" / f"{c}.npz") for c in load_splits(ROOT / "data" / "splits")["train"]]
    jobs += [(c, proc / "weak" / f"{c}.npz") for c in pd.read_csv(ROOT / args.weak_list).chip_id]
    for cid, f in tqdm(jobs, desc="sar teacher", mininterval=20):
        if (out / f"{cid}.npz").exists() or not f.exists():
            continue
        s1 = np.load(f)["s1"].astype(np.float32)
        x, finite = build_channels(s1, stats, f1, 0.0)
        xt = torch.from_numpy(x)[None].to(dev)
        p = np.mean([tta_prob(m, xt, T, args.views)[0].cpu().numpy() for m, T in models], 0)
        np.savez_compressed(out / f"{cid}.npz", p_t=u8(p), c_t=u8(np.abs(2 * p - 1)),
                            cloud=np.zeros(p.shape, np.uint8), s2_valid=finite)
    print(f"{len(jobs)} chips -> {out}")


if __name__ == "__main__":
    main()
