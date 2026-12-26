"""Otsu threshold baselines on S1 VH (spec Section 13). No training.

Variants (all scored with the shared evaluator):
  Otsu        : per chip, threshold_otsu on valid VH dB pixels; water = VH < t   (exactly as in the spec)
  Otsu_global : one threshold = Otsu over pooled VH of the TRAIN split (common in the literature)
  Otsu_s1hand : the dataset-supplied S1OtsuLabelHand rasters (Bonafilia et al. reference)

-> runs/{variant}/final_metrics.json and per_chip_{split}.csv
"""
from __future__ import annotations

import _common  # noqa: F401
import numpy as np
from skimage.filters import threshold_otsu

from floodkd.evaluation import evaluate_predictions
from floodkd.io import hand_path, load_splits, read_raster
from floodkd.utils import data_path, load_config, save_json


def otsu_chip(vh: np.ndarray) -> np.ndarray:
    ok = np.isfinite(vh)
    if ok.sum() < 10:
        return np.zeros(vh.shape, np.float32)
    return ((vh < threshold_otsu(vh[ok])) & ok).astype(np.float32)


def main() -> None:
    args = _common.base_parser(__doc__).parse_args()
    cfg = load_config(args.config, args.set)
    proc, raw = data_path(cfg, "processed"), data_path(cfg, "raw")
    splits = load_splits(data_path(cfg, "splits"))

    pooled = []
    rng = np.random.default_rng(0)
    for cid in splits["train"]:
        vh = np.load(proc / "train" / f"{cid}.npz")["s1"][1].astype(np.float32)
        v = vh[np.isfinite(vh)]
        pooled.append(rng.choice(v, min(len(v), 20000), replace=False))
    t_global = float(threshold_otsu(np.concatenate(pooled)))
    print(f"global train Otsu threshold on VH: {t_global:.2f} dB")

    variants = {
        "Otsu": lambda cid, s1: otsu_chip(s1[1]),
        "Otsu_global": lambda cid, s1: ((s1[1] < t_global) & np.isfinite(s1[1])).astype(np.float32),
        "Otsu_s1hand": lambda cid, s1: (read_raster(hand_path(raw, cid, "S1OtsuLabelHand"))[0] == 1).astype(np.float32),
    }
    for name, fn in variants.items():
        out = data_path(cfg, "runs") / name
        out.mkdir(parents=True, exist_ok=True)
        final = {"run_id": name, "seed": 0, "params": 0}
        if name == "Otsu_global":
            final["threshold_db"] = t_global
        for split in ("valid", "test", "bolivia"):
            probs, labels, s1s = [], [], []
            for cid in splits[split]:
                z = np.load(proc / split / f"{cid}.npz")
                s1 = z["s1"].astype(np.float32)
                probs.append(fn(cid, s1))
                labels.append(z["label"])
                s1s.append(s1)
            res, chips = evaluate_predictions(probs, labels, s1s, splits[split])
            final[split] = res
            chips.to_csv(out / f"per_chip_{split}.csv", index=False)
            print(f"{name:12s} {split:8s} water IoU {res['water_iou']:.4f} [{res['iou_ci_lo']:.3f}, "
                  f"{res['iou_ci_hi']:.3f}]  F1 {res['f1']:.4f}  P {res['precision']:.3f} R {res['recall']:.3f}")
        save_json(final, out / "final_metrics.json")


if __name__ == "__main__":
    main()
