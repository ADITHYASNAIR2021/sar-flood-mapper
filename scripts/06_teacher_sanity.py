"""Teacher sanity check on the 90 TEST S2Hand chips (spec Section 7.2) -- evaluation only. **Env B.**

Must reach water IoU >= 0.70 (expected ~0.80-0.83). Also scores Bolivia and saves teacher
probability maps for test / Bolivia to data/teacher_eval/{id}.npz (optical upper-bound baseline,
scored in Env A by 17_make_tables.py) and 5 overlay figures.

    .venv-teacher/Scripts/python scripts/06_teacher_sanity.py
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np
import rasterio
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from _teacher import ROOT, load_teacher, preprocess, teacher_prob  # noqa: E402

from floodkd.io import hand_path, load_splits  # noqa: E402


def main() -> None:
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, mean, std, bands = load_teacher(dev)
    print("teacher bands:", bands, "| mean", mean.round(4).tolist(), "| std", std.round(4).tolist())
    raw = ROOT / "data" / "raw"
    splits = load_splits(ROOT / "data" / "splits")
    out_dir = ROOT / "data" / "teacher_eval"
    out_dir.mkdir(parents=True, exist_ok=True)
    results = {}
    for split in ("test", "bolivia"):
        tp = fp = fn = 0
        t0 = time.time()
        for cid in splits[split]:
            with rasterio.open(hand_path(raw, cid, "S2Hand")) as src:
                s2 = src.read()
            with rasterio.open(hand_path(raw, cid, "LabelHand")) as src:
                y = src.read(1)
            p = teacher_prob(model, preprocess(s2, mean, std)[None], dev)[0]
            np.savez_compressed(out_dir / f"{cid}.npz", p_t=np.round(p * 255).astype(np.uint8))
            v = y != -1
            pred = p >= 0.5
            tp += int((pred & (y == 1) & v).sum())
            fp += int((pred & (y == 0) & v).sum())
            fn += int((~pred & (y == 1) & v).sum())
        iou = tp / max(tp + fp + fn, 1)
        results[split] = iou
        print(f"teacher {split}: water IoU {iou:.4f} (TP {tp} FP {fp} FN {fn}) "
              f"{(time.time() - t0) / len(splits[split]):.2f}s/chip")
    if results["test"] < 0.70:
        print("SANITY FAILED: check band order / scaling / class index")
        sys.exit(1)
    print("SANITY PASSED")


if __name__ == "__main__":
    main()
