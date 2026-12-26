"""Input encoding (feature F1), geometric augmentation and cropping.

All geometric ops act on a dict of arrays shaped (..., H, W) so that inputs, labels,
teacher maps and weights stay perfectly aligned.
"""
from __future__ import annotations

import numpy as np

CHANNELS_F1 = ("VV", "VH", "VV-VH")


def build_channels(s1_db: np.ndarray, stats: dict, f1: bool, jitter_db: float = 0.0) -> tuple[np.ndarray, np.ndarray]:
    """Encode raw S1 dB (2, H, W, NaN outside swath) into a normalised (3, H, W) float32 array.

    Parameters
    ----------
    s1_db : VV, VH in dB, NaN where missing.
    stats : dict from data/stats.json with keys 'VV', 'VH', 'VV-VH' -> {p1, p99, mean, std}.
    f1 : SAR-aware encoding on (VV, VH, VV-VH) vs off (VV, VH, zeros).
    jitter_db : additive dB offset applied to both VV and VH (F1 augmentation); 0 disables.

    Returns
    -------
    x : (3, H, W) float32, NaN replaced by 0 after normalisation.
    finite : (H, W) bool, all S1 channels finite.
    """
    vv = s1_db[0].astype(np.float32)
    vh = s1_db[1].astype(np.float32)
    if jitter_db:
        vv = vv + jitter_db
        vh = vh + jitter_db
    finite = np.isfinite(vv) & np.isfinite(vh)
    chans = [_norm(vv, stats["VV"]), _norm(vh, stats["VH"])]
    if f1:
        chans.append(_norm(vv - vh, stats["VV-VH"]))
    else:
        chans.append(np.zeros_like(vv))
    x = np.stack(chans, 0)
    x[:, ~finite] = 0.0
    x[~np.isfinite(x)] = 0.0
    return x.astype(np.float32), finite


def build_optical(s2: np.ndarray, stats: dict, gain: float = 1.0, offset: float = 0.0) -> tuple[np.ndarray, np.ndarray]:
    """Encode 6 optical bands (reflectance, NaN where missing) for the optical student: clip to [0, 1], standardise.

    ``gain`` / ``offset`` imitate the brightness difference between top-of-atmosphere and surface products (training only).
    """
    finite = np.isfinite(s2).all(0)
    x = np.clip(np.nan_to_num(s2.astype(np.float32)) * gain + offset, 0.0, 1.0)
    x = (x - np.asarray(stats["mean"], np.float32)[:, None, None]) / np.asarray(stats["std"], np.float32)[:, None, None]
    x[:, ~finite] = 0.0
    return x, finite


def _norm(a: np.ndarray, s: dict) -> np.ndarray:
    return (np.clip(a, s["p1"], s["p99"]) - s["mean"]) / s["std"]


# --------------------------------------------------------------------------- geometry
def random_crop_params(h: int, w: int, size: int, rng: np.random.Generator) -> tuple[int, int]:
    if size >= h and size >= w:
        return 0, 0
    return int(rng.integers(0, h - size + 1)), int(rng.integers(0, w - size + 1))


def crop(arr: np.ndarray, top: int, left: int, size: int) -> np.ndarray:
    return arr[..., top: top + size, left: left + size]


def augment_params(rng: np.random.Generator) -> tuple[bool, bool, int]:
    """(hflip, vflip, k) with k quarter-turns."""
    return bool(rng.random() < 0.5), bool(rng.random() < 0.5), int(rng.integers(0, 4))


def apply_geom(arr: np.ndarray, hflip: bool, vflip: bool, k: int) -> np.ndarray:
    """Apply the same flips/rotation to any (..., H, W) array."""
    if hflip:
        arr = arr[..., :, ::-1]
    if vflip:
        arr = arr[..., ::-1, :]
    if k:
        arr = np.rot90(arr, k, axes=(-2, -1))
    return np.ascontiguousarray(arr)


def augment_sample(sample: dict[str, np.ndarray], rng: np.random.Generator, crop_size: int | None) -> dict[str, np.ndarray]:
    """Random crop + flip + rot90 applied identically to every array in ``sample``."""
    first = next(iter(sample.values()))
    h, w = first.shape[-2:]
    out = dict(sample)
    if crop_size:
        t, l = random_crop_params(h, w, crop_size, rng)
        out = {k: crop(v, t, l, crop_size) for k, v in out.items()}
    hf, vf, k = augment_params(rng)
    return {kk: apply_geom(v, hf, vf, k) for kk, v in out.items()}


# --------------------------------------------------------------------------- auxiliary inputs (follow-up Tier 3)
AUX_CHANNELS = ("occ", "hand", "slope")


def aux_channels(dem: np.ndarray, occ: np.ndarray, which: list[str] | tuple[str, ...]) -> np.ndarray:
    """Static, date-independent inputs from the DEM and JRC water occurrence, each scaled to about [-1, 1].

    occ   : JRC Global Surface Water occurrence (% of 1984-2021 observations that were water) / 50 - 1
    hand  : height above the lowest ground within ~1 km (a HAND proxy, no flow routing), clipped to 0-30 m
    slope : terrain slope in degrees, clipped to 0-30
    """
    from scipy.ndimage import gaussian_filter, minimum_filter

    out = []
    z = gaussian_filter(dem.astype(np.float32), 2.0)
    for k in which:
        if k == "occ":
            out.append(occ.astype(np.float32) / 50.0 - 1.0)
        elif k == "hand":
            low = minimum_filter(z, size=101, mode="nearest")
            out.append(np.clip(z - low, 0, 30) / 15.0 - 1.0)
        elif k == "slope":
            gy, gx = np.gradient(z, 10.0)
            out.append(np.clip(np.degrees(np.arctan(np.hypot(gx, gy))), 0, 30) / 15.0 - 1.0)
        else:
            raise ValueError(f"unknown aux channel {k}; choose from {AUX_CHANNELS}")
    return np.stack(out).astype(np.float16)
