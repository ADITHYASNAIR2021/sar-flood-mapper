"""Shared evaluator: scores any method's water-probability maps under one protocol (spec Section 12.1)."""
from __future__ import annotations

import numpy as np
import pandas as pd

from .metrics import CalibrationAccumulator, Confusion, bootstrap_iou_ci, iou, summary


def valid_mask(label: np.ndarray, s1: np.ndarray) -> np.ndarray:
    """Pixels scored: label != -1 and all S1 channels finite."""
    return (label != -1) & np.isfinite(s1).all(0)


def evaluate_predictions(probs: list[np.ndarray], labels: list[np.ndarray], s1s: list[np.ndarray],
                         ids: list[str], threshold: float = 0.5, bins: int = 15, n_boot: int = 1000,
                         seed: int = 0) -> tuple[dict, pd.DataFrame]:
    """Pooled metrics (+95% bootstrap CI, ECE/Brier/NLL, confusion) and a per-chip table."""
    conf = Confusion()
    cal = CalibrationAccumulator(bins)
    rows = []
    for p, y, s1, cid in zip(probs, labels, s1s, ids):
        v = valid_mask(y, s1)
        tp, fp, fn, tn = conf.update(p >= threshold, y == 1, v)
        cal.update(p, y == 1, v)
        rows.append({"chip_id": cid, "tp": tp, "fp": fp, "fn": fn, "tn": tn, "iou": iou(tp, fp, fn),
                     "water_frac": (tp + fn) / max(tp + fp + fn + tn, 1)})
    res = summary(conf)
    res.update(cal.summary())
    lo, hi = bootstrap_iou_ci(conf, n_boot, seed) if n_boot > 0 else (float("nan"), float("nan"))
    res["iou_ci_lo"], res["iou_ci_hi"] = lo, hi
    res["reliability"] = cal.diagram()
    res["n_chips"] = len(ids)
    return res, pd.DataFrame(rows)
