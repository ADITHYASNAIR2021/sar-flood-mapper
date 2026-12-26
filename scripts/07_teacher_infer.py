"""Teacher soft labels + cloud probability for TRAIN hand chips and selected WEAK chips (spec 7.3-7.4). **Env B.**

Never run on valid / test / Bolivia for training purposes. Per chip writes data/teacher/{id}.npz:
  p_t      uint8  round(255 * softmax water prob)
  c_t      uint8  round(255 * confidence)     margin |2p-1|  (or 1 - H(p)/ln2 with --confidence entropy)
  cloud    uint8  round(255 * cloud prob)     s2cloudless on L1C (heuristic fallback)
  s2_valid bool   all teacher bands > 0 and finite

With --index also writes data/teacher_index/{id}.npz for the WEAK_INDEX fallback run (spec 14/23):
  weak chips: p_t = S2IndexLabelWeak (hard 0/1); train chips: p_t = (MNDWI > 0) computed from S2Hand;
  c_t = clip(|MNDWI| / 0.2, 0, 1) (index margin as confidence); cloud identical; s2_valid &= label != -1.

    .venv-teacher/Scripts/python scripts/07_teacher_infer.py [--index] [--batch 4]
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import rasterio
import torch
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from _teacher import BAND_IDX, ROOT, load_teacher, preprocess, teacher_prob, teacher_prob_tta  # noqa: E402

from floodkd.cloud import cloud_prob, s2_valid_mask  # noqa: E402
from floodkd.io import hand_path, load_splits, weak_path  # noqa: E402


def u8(a: np.ndarray) -> np.ndarray:
    return np.round(np.clip(a, 0, 1) * 255).astype(np.uint8)


def mndwi(s2: np.ndarray) -> np.ndarray:
    g = s2[2].astype(np.float32)
    sw = s2[11].astype(np.float32)
    return (g - sw) / np.maximum(g + sw, 1.0)


def confidence(p: np.ndarray, kind: str) -> np.ndarray:
    if kind == "entropy":
        q = np.clip(p, 1e-6, 1 - 1e-6)
        return 1.0 - (-(q * np.log(q) + (1 - q) * np.log(1 - q))) / np.log(2)
    return np.abs(2 * p - 1)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--batch", type=int, default=4)
    ap.add_argument("--confidence", choices=["margin", "entropy"], default="margin")
    ap.add_argument("--cloud", choices=["s2cloudless", "heuristic"], default="s2cloudless")
    ap.add_argument("--index", action="store_true", help="also write WEAK_INDEX fallback targets")
    ap.add_argument("--overwrite", action="store_true")
    ap.add_argument("--tta", action="store_true", help="average the teacher over 4 flips (follow-up Tier 2)")
    ap.add_argument("--out", default="data/teacher", help="output folder (e.g. data/teacher_tta with --tta)")
    ap.add_argument("--weak-list", default="data/splits/weak_selected.csv",
                    help="CSV with a chip_id column (e.g. data/splits/weak_pool_after_filter.csv for FULL_WEAK4K)")
    args = ap.parse_args()

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, mean, std, _ = load_teacher(dev)
    raw = ROOT / "data" / "raw"
    out = ROOT / args.out
    out_idx = ROOT / "data" / "teacher_index"
    out.mkdir(parents=True, exist_ok=True)
    out_idx.mkdir(parents=True, exist_ok=True)

    jobs = [(c, hand_path(raw, c, "S2Hand"), None) for c in load_splits(ROOT / "data" / "splits")["train"]]
    weak = pd.read_csv(ROOT / args.weak_list).chip_id.tolist()
    jobs += [(c, weak_path(raw, c, "S2Weak"), weak_path(raw, c, "S2IndexLabelWeak")) for c in weak]
    todo = [j for j in jobs if args.overwrite or not (out / f"{j[0]}.npz").exists()]
    missing = [j for j in todo if not j[1].exists()]
    if missing:
        print(f"WARNING: {len(missing)} S2 rasters not downloaded yet (e.g. {missing[0][1].name}); "
              f"processing the rest - rerun later to fill in")
        todo = [j for j in todo if j[1].exists() and (j[2] is None or j[2].exists())]
    print(f"{len(jobs)} chips ({len(jobs) - len(weak)} train + {len(weak)} weak); {len(todo)} to do")

    methods: dict[str, int] = {}
    t0 = time.time()
    for i in tqdm(range(0, len(todo), args.batch), desc="teacher"):
        chunk = todo[i: i + args.batch]
        s2s = []
        for _, p, _ in chunk:
            with rasterio.open(p) as src:
                s2s.append(src.read())
        xs = np.stack([preprocess(s, mean, std) for s in s2s])
        probs = teacher_prob_tta(model, xs, dev) if args.tta else teacher_prob(model, xs, dev)
        for (cid, _, idx_path), s2, p in zip(chunk, s2s, probs):
            cl, used = cloud_prob(s2, args.cloud, 4)
            methods[used] = methods.get(used, 0) + 1
            valid = s2_valid_mask(s2, BAND_IDX)
            np.savez_compressed(out / f"{cid}.npz", p_t=u8(p), c_t=u8(confidence(p, args.confidence)),
                                cloud=u8(cl), s2_valid=valid)
            if args.index:
                m = mndwi(s2)
                if idx_path is not None:
                    with rasterio.open(idx_path) as src:
                        lab = src.read(1)
                    pi = (lab == 1).astype(np.float32)
                    v = valid & (lab != -1)
                else:
                    pi = (m > 0).astype(np.float32)
                    v = valid
                np.savez_compressed(out_idx / f"{cid}.npz", p_t=u8(pi), c_t=u8(np.abs(m) / 0.2), cloud=u8(cl),
                                    s2_valid=v)
    print(f"done in {(time.time() - t0) / 60:.1f} min; cloud methods used: {methods}")


if __name__ == "__main__":
    main()
