"""Inference-time boosts (follow-up Tier 1): test-time augmentation over the D4 symmetry group, seed ensembles
and a decision threshold tuned on validation. Probabilities are averaged *after* each seed's own temperature."""
from __future__ import annotations

import numpy as np
import torch

from .evaluation import valid_mask

# (rot90 k, horizontal flip) pairs; the first 4 are the flip group {id, h, rot180, v}, all 8 the full D4 group
D4 = [(0, False), (0, True), (2, False), (2, True), (1, False), (3, False), (1, True), (3, True)]


def apply_view(x: torch.Tensor, k: int, flip: bool) -> torch.Tensor:
    """Transform (..., H, W): optional horizontal flip, then rotate by k * 90 degrees."""
    if flip:
        x = torch.flip(x, (-1,))
    return torch.rot90(x, k, (-2, -1))


def invert_view(x: torch.Tensor, k: int, flip: bool) -> torch.Tensor:
    """Exact inverse of :func:`apply_view`."""
    x = torch.rot90(x, -k, (-2, -1))
    return torch.flip(x, (-1,)) if flip else x


@torch.no_grad()
def tta_prob(model: torch.nn.Module, x: torch.Tensor, temperature: float = 1.0, n_views: int = 8,
             amp: bool = True) -> torch.Tensor:
    """Mean calibrated water probability over ``n_views`` D4 views. x (B, 3, H, W) -> (B, H, W)."""
    if n_views not in (1, 2, 4, 8):
        raise ValueError("n_views must be 1, 2, 4 or 8")
    model.eval()
    acc = None
    for k, f in D4[:n_views]:
        with torch.autocast(device_type=x.device.type, dtype=torch.float16, enabled=amp and x.device.type == "cuda"):
            z = model(apply_view(x, k, f))
        p = torch.sigmoid(invert_view(z.float(), k, f)[:, 0] / temperature)
        acc = p if acc is None else acc + p
    return acc / n_views


def iou_vs_threshold(probs: list[np.ndarray], labels: list[np.ndarray], s1s: list[np.ndarray],
                     thresholds: np.ndarray, bins: int = 1000) -> np.ndarray:
    """Pooled water IoU for every threshold (exact for thresholds on the 1/bins grid), from one pass."""
    hw, hn = np.zeros(bins), np.zeros(bins)
    for p, y, s1 in zip(probs, labels, s1s):
        v = valid_mask(y, s1)
        idx = np.clip((p[v] * bins).astype(np.int64), 0, bins - 1)
        water = y[v] == 1
        hw += np.bincount(idx[water], minlength=bins)
        hn += np.bincount(idx[~water], minlength=bins)
    out = []
    for t in thresholds:
        b = int(round(float(t) * bins))
        tp, fp, fn = hw[b:].sum(), hn[b:].sum(), hw[:b].sum()
        out.append(tp / max(tp + fp + fn, 1))
    return np.asarray(out)


def tune_threshold(probs: list[np.ndarray], labels: list[np.ndarray], s1s: list[np.ndarray],
                   lo: float = 0.30, hi: float = 0.70, step: float = 0.02) -> tuple[float, float]:
    """Threshold maximising pooled IoU (use on the VALIDATION split only). Returns (threshold, IoU)."""
    grid = np.round(np.arange(lo, hi + 1e-9, step), 4)
    ious = iou_vs_threshold(probs, labels, s1s, grid)
    i = int(np.argmax(ious))
    return float(grid[i]), float(ious[i])
