"""Score predictions produced outside Env A (TerraMind baseline, Prithvi teacher) with the shared evaluator.

    python scripts/score_external.py --run TERRAMIND_TINY_S1_seed0           # runs/<run>/preds_all/{split}/{id}.npz (prob)
    python scripts/score_external.py --teacher                               # data/teacher_eval/{id}.npz (p_t), S2 input

Writes runs/<run>/final_metrics.json + per_chip_{split}.csv in the same format as 10_evaluate.py.
"""
from __future__ import annotations

import argparse
import json

import _common  # noqa: F401
import numpy as np

from floodkd.evaluation import evaluate_predictions
from floodkd.io import load_splits
from floodkd.utils import ROOT, save_json


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--run", default=None)
    ap.add_argument("--teacher", action="store_true")
    args = ap.parse_args()
    splits = load_splits(ROOT / "data" / "splits")
    if args.teacher:
        run_dir, key, name = ROOT / "runs" / "TEACHER_S2", "p_t", "TEACHER_S2"
        src = lambda split, c: ROOT / "data" / "teacher_eval" / f"{c}.npz"  # noqa: E731
        todo = ("test", "bolivia")
    else:
        run_dir, key, name = ROOT / "runs" / args.run, "prob", args.run.rsplit("_seed", 1)[0]
        src = lambda split, c: run_dir / "preds_all" / split / f"{c}.npz"  # noqa: E731
        todo = ("valid", "test", "bolivia")
    run_dir.mkdir(parents=True, exist_ok=True)
    final = {"run_id": name, "seed": int(args.run.rsplit("_seed", 1)[1]) if args.run else 0}
    ts = run_dir / "train_summary.json"
    if ts.exists():
        final.update({k: v for k, v in json.loads(ts.read_text()).items() if k in ("params", "best_val_water_iou")})
    if args.teacher:
        final["params"] = 300_000_000  # Prithvi-EO-2.0-300M (approximate, from the model name)
    for split in todo:
        probs, labels, s1s = [], [], []
        for c in splits[split]:
            probs.append(np.load(src(split, c))[key].astype(np.float32) / 255.0)
            z = np.load(ROOT / "data" / "processed" / split / f"{c}.npz")
            labels.append(z["label"])
            s1s.append(z["s1"])
        res, chips = evaluate_predictions(probs, labels, s1s, splits[split])
        res["reliability_raw"] = res.pop("reliability")
        res["ece_raw"] = res["ece"]
        final[split] = res
        chips.to_csv(run_dir / f"per_chip_{split}.csv", index=False)
        print(f"{name} {split}: water IoU {res['water_iou']:.4f} [{res['iou_ci_lo']:.3f}, {res['iou_ci_hi']:.3f}] "
              f"F1 {res['f1']:.4f} ECE {res['ece']:.4f}")
    save_json(final, run_dir / "final_metrics.json")


if __name__ == "__main__":
    main()
