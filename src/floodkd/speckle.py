"""Speckle filtering for Sentinel-1 (optional part of feature F1).

We implement the classic Lee filter (Lee, 1980) with a square window, operating on linear
intensity and returning dB. Refined Lee (edge-aligned windows) is ~10x slower in pure numpy;
the plain Lee filter is accepted by the spec (Section 6.9) and is what we use.
"""
from __future__ import annotations

import numpy as np
from scipy.ndimage import uniform_filter


def lee_filter_db(img_db: np.ndarray, size: int = 7, enl: float = 4.4) -> np.ndarray:
    """Lee filter on a single-band dB image; NaNs are preserved.

    enl : equivalent number of looks (Sentinel-1 IW GRD high-res ~4.4).
    """
    nan = ~np.isfinite(img_db)
    lin = np.where(nan, 0.0, 10.0 ** (img_db / 10.0)).astype(np.float64)
    valid = (~nan).astype(np.float64)
    cnt = uniform_filter(valid, size)
    cnt = np.maximum(cnt, 1e-6)
    mean = uniform_filter(lin, size) / cnt
    sq = uniform_filter(lin * lin, size) / cnt
    var = np.maximum(sq - mean * mean, 0.0)
    noise_var = (mean ** 2) / enl  # multiplicative speckle variance
    k = np.clip((var - noise_var) / np.maximum(var, 1e-12), 0.0, 1.0)
    out = mean + k * (lin - mean)
    out_db = 10.0 * np.log10(np.maximum(out, 1e-10))
    out_db[nan] = np.nan
    return out_db.astype(np.float32)


def lee_filter_s1(s1_db: np.ndarray, size: int = 7) -> np.ndarray:
    """Apply :func:`lee_filter_db` to each band of a (C, H, W) array."""
    return np.stack([lee_filter_db(b, size) for b in s1_db], 0)
