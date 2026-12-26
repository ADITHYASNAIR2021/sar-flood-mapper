"""Segmentation, calibration and statistical metrics (spec Section 12.2)."""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np


@dataclass
class Confusion:
    """Pooled pixel confusion counts for the water class + per-chip counts."""

    tp: int = 0
    fp: int = 0
    fn: int = 0
    tn: int = 0
    per_chip: list[tuple[int, int, int, int]] = field(default_factory=list)

    def update(self, pred: np.ndarray, y: np.ndarray, valid: np.ndarray) -> tuple[int, int, int, int]:
        p = pred[valid].astype(bool)
        t = y[valid].astype(bool)
        tp = int(np.sum(p & t))
        fp = int(np.sum(p & ~t))
        fn = int(np.sum(~p & t))
        tn = int(np.sum(~p & ~t))
        self.tp += tp
        self.fp += fp
        self.fn += fn
        self.tn += tn
        self.per_chip.append((tp, fp, fn, tn))
        return tp, fp, fn, tn


def iou(tp: int, fp: int, fn: int, empty: float = 1.0) -> float:
    d = tp + fp + fn
    return tp / d if d else empty


def summary(c: Confusion) -> dict[str, float]:
    """Pooled metrics + mean per-chip IoU (chips with no water and no predicted water -> IoU = 1)."""
    tp, fp, fn, tn = c.tp, c.fp, c.fn, c.tn
    water_iou = iou(tp, fp, fn)
    land_iou = iou(tn, fn, fp)
    prec = tp / (tp + fp) if tp + fp else 0.0
    rec = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
    tot = tp + fp + fn + tn
    return {
        "water_iou": water_iou,
        "land_iou": land_iou,
        "miou": (water_iou + land_iou) / 2,
        "f1": f1,
        "precision": prec,
        "recall": rec,
        "accuracy": (tp + tn) / tot if tot else 0.0,
        "chip_mean_iou": float(np.mean([iou(a, b, d) for a, b, d, _ in c.per_chip])) if c.per_chip else 0.0,
        "tp": tp, "fp": fp, "fn": fn, "tn": tn,
    }


def per_chip_iou(c: Confusion) -> np.ndarray:
    return np.array([iou(a, b, d) for a, b, d, _ in c.per_chip])


def bootstrap_iou_ci(c: Confusion, n: int = 1000, seed: int = 0, alpha: float = 0.05) -> tuple[float, float]:
    """95% CI of pooled water IoU via chip-level bootstrap."""
    arr = np.array(c.per_chip, dtype=np.float64)  # (N, 4)
    rng = np.random.default_rng(seed)
    vals = []
    for _ in range(n):
        s = arr[rng.integers(0, len(arr), len(arr))].sum(0)
        vals.append(iou(s[0], s[1], s[2]))
    return float(np.quantile(vals, alpha / 2)), float(np.quantile(vals, 1 - alpha / 2))


# --------------------------------------------------------------------------- calibration
class CalibrationAccumulator:
    """Accumulates (prob, label) histograms for ECE / reliability diagrams and Brier / NLL sums."""

    def __init__(self, bins: int = 15) -> None:
        self.bins = bins
        self.count = np.zeros(bins)
        self.conf_sum = np.zeros(bins)
        self.pos = np.zeros(bins)
        self.brier = 0.0
        self.nll = 0.0
        self.n = 0

    def update(self, prob: np.ndarray, y: np.ndarray, valid: np.ndarray) -> None:
        p = prob[valid].astype(np.float64)
        t = y[valid].astype(np.float64)
        idx = np.clip((p * self.bins).astype(int), 0, self.bins - 1)
        self.count += np.bincount(idx, minlength=self.bins)
        self.conf_sum += np.bincount(idx, weights=p, minlength=self.bins)
        self.pos += np.bincount(idx, weights=t, minlength=self.bins)
        self.brier += float(np.sum((p - t) ** 2))
        pc = np.clip(p, 1e-7, 1 - 1e-7)
        self.nll += float(-np.sum(t * np.log(pc) + (1 - t) * np.log(1 - pc)))
        self.n += len(p)

    def ece(self) -> float:
        """Expected calibration error on the predicted water probability (equal-width bins)."""
        m = self.count > 0
        acc = self.pos[m] / self.count[m]
        conf = self.conf_sum[m] / self.count[m]
        return float(np.sum(self.count[m] / self.count.sum() * np.abs(acc - conf)))

    def diagram(self) -> dict[str, list[float]]:
        m = self.count > 0
        centers = (np.arange(self.bins) + 0.5) / self.bins
        return {
            "center": centers[m].tolist(),
            "frac_pos": (self.pos[m] / self.count[m]).tolist(),
            "mean_conf": (self.conf_sum[m] / self.count[m]).tolist(),
            "count": self.count[m].tolist(),
        }

    def summary(self) -> dict[str, float]:
        return {"ece": self.ece(), "brier": self.brier / max(self.n, 1), "nll": self.nll / max(self.n, 1)}


def ece_from_arrays(prob: np.ndarray, y: np.ndarray, bins: int = 15) -> float:
    acc = CalibrationAccumulator(bins)
    acc.update(prob, y, np.ones_like(y, dtype=bool))
    return acc.ece()


# --------------------------------------------------------------------------- uncertainty quality
def risk_coverage(unc: np.ndarray, correct: np.ndarray, pred: np.ndarray, y: np.ndarray,
                  coverages: np.ndarray | None = None) -> dict[str, list[float]]:
    """Keep the most-certain x% pixels; report error rate and water IoU at each coverage."""
    if coverages is None:
        coverages = np.linspace(0.1, 1.0, 19)
    order = np.argsort(unc, kind="stable")
    n = len(order)
    out = {"coverage": [], "error": [], "water_iou": []}
    for c in coverages:
        k = max(1, int(round(c * n)))
        sel = order[:k]
        p, t = pred[sel].astype(bool), y[sel].astype(bool)
        out["coverage"].append(float(c))
        out["error"].append(float(1 - correct[sel].mean()))
        out["water_iou"].append(iou(int(np.sum(p & t)), int(np.sum(p & ~t)), int(np.sum(~p & t))))
    return out


def auroc(score: np.ndarray, label: np.ndarray) -> float:
    """AUROC of ``score`` for detecting ``label==1`` (rank-based, ties averaged)."""
    from scipy.stats import rankdata

    label = label.astype(bool)
    n1, n0 = label.sum(), (~label).sum()
    if n1 == 0 or n0 == 0:
        return float("nan")
    r = rankdata(score)
    return float((r[label].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))
