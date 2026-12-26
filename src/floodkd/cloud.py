"""Cloud probability for Sentinel-2 L1C chips (spec Section 7.4).

Primary: s2cloudless (LightGBM pixel classifier on TOA reflectance), run at reduced resolution
and bilinearly upsampled. Fallback: a simple blue/cirrus heuristic (flagged in outputs).
Only numpy/scipy/s2cloudless are imported so this works in both environments.
"""
from __future__ import annotations

import numpy as np
from scipy.ndimage import zoom

_DETECTOR = None


def _detector():
    global _DETECTOR
    if _DETECTOR is None:
        from s2cloudless import S2PixelCloudDetector

        # all_bands=True: pass the full 13-band stack; s2cloudless selects B01,B02,B04,B05,B08,B8A,B09,B10,B11,B12.
        _DETECTOR = S2PixelCloudDetector(threshold=0.4, all_bands=True, average_over=1, dilation_size=0)
    return _DETECTOR


def _downsample(s2_refl: np.ndarray, f: int) -> np.ndarray:
    """Block-mean downsample (13, H, W) by factor f -> (H/f, W/f, 13)."""
    c, h, w = s2_refl.shape
    a = s2_refl[:, : h - h % f, : w - w % f].reshape(c, h // f, f, w // f, f).mean((2, 4))
    return np.moveaxis(a, 0, -1)


def cloud_prob_s2cloudless(s2_dn: np.ndarray, downsample: int = 4) -> np.ndarray:
    """(13, H, W) uint16 DN -> (H, W) float32 cloud probability in [0, 1]."""
    refl = s2_dn.astype(np.float32) / 10000.0
    small = _downsample(refl, downsample)[None]
    p = _detector().get_cloud_probability_maps(small)[0]
    h, w = s2_dn.shape[1:]
    up = zoom(p, (h / p.shape[0], w / p.shape[1]), order=1)
    return np.clip(up, 0, 1).astype(np.float32)


def cloud_prob_heuristic(s2_dn: np.ndarray) -> np.ndarray:
    """Fallback: clip((B02 - 0.15)/0.15, 0, 1), max-combined with cirrus B10 > 0.012."""
    b02 = s2_dn[1].astype(np.float32) / 10000.0
    b10 = s2_dn[10].astype(np.float32) / 10000.0
    return np.maximum(np.clip((b02 - 0.15) / 0.15, 0, 1), (b10 > 0.012).astype(np.float32))


def cloud_prob(s2_dn: np.ndarray, method: str = "s2cloudless", downsample: int = 4) -> tuple[np.ndarray, str]:
    """Returns (probability map, method actually used)."""
    if method == "s2cloudless":
        try:
            return cloud_prob_s2cloudless(s2_dn, downsample), "s2cloudless"
        except ImportError:
            pass
    return cloud_prob_heuristic(s2_dn), "heuristic"


def s2_valid_mask(s2_dn: np.ndarray, band_idx: list[int]) -> np.ndarray:
    """True where all used bands are finite and > 0 (no-data in L1C chips is 0)."""
    b = s2_dn[band_idx].astype(np.float32)
    return (np.isfinite(b) & (b > 0)).all(0)
