"""Large-scene flood mapping by overlapping 512x512 tiles (CLI only; the web demo keeps its 512x512 / 20 MB limit).

The scene is processed in horizontal strips, so memory stays ~ a few strips wide whatever the scene height.
Neighbouring tiles overlap (default 64 px) and are blended with a linear ramp weight, which removes tile seams.
Probability and uncertainty are blended; the water mask is thresholded after blending. Pixels outside the
swath (NaN / nodata) are written as nodata (255).
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

import numpy as np

from floodmap import ALLOWED_EXT, DISCLAIMER, InputError, check_backscatter, check_optical, pixel_area_m2

TILE = 512
MAX_PIXELS = 2_000_000_000  # ~ 45k x 45k, larger than one full Sentinel-1 IW scene at 10 m


class _Mapper(Protocol):
    def predict(self, s1_db: np.ndarray, profile: dict | None = None, mc_samples: int = 20,
                threshold: float = 0.5, optical: np.ndarray | None = None): ...


@dataclass
class SceneSummary:
    height: int
    width: int
    tiles: int
    tiles_skipped: int
    water_km2: float
    valid_km2: float
    mean_uncertainty: float
    seconds: float


def tile_starts(n: int, tile: int = TILE, overlap: int = 64) -> list[int]:
    """Start offsets covering [0, n) with tiles of ``tile`` and at least ``overlap`` px overlap; the last tile
    ends exactly at n (no padding unless n < tile)."""
    if not 0 <= overlap < tile:
        raise ValueError("overlap must be in [0, tile)")
    if n <= tile:
        return [0]
    stride = tile - overlap
    starts = list(range(0, n - tile + 1, stride))
    if starts[-1] != n - tile:
        starts.append(n - tile)
    return starts


def blend_weight(tile: int = TILE, overlap: int = 64) -> np.ndarray:
    """(tile, tile) weight: 1 in the centre, linear ramp down to 1/(overlap+1) over ``overlap`` px at each edge."""
    ramp = np.ones(tile, np.float32)
    if overlap:
        r = (np.arange(overlap, dtype=np.float32) + 1) / (overlap + 1)
        ramp[:overlap] = r
        ramp[-overlap:] = r[::-1]
    return np.outer(ramp, ramp)


def open_scene(path: str | Path, max_pixels: int = MAX_PIXELS):
    """Validate a (possibly large) Sentinel-1 VV/VH dB GeoTIFF and return the open rasterio dataset."""
    import rasterio
    from rasterio.errors import RasterioIOError

    p = Path(path)
    if p.suffix.lower() not in ALLOWED_EXT:
        raise InputError("Only GeoTIFF files (.tif / .tiff) are accepted.")
    try:
        src = rasterio.open(p)
    except (RasterioIOError, Exception) as e:  # noqa: BLE001 - never leak internals
        raise InputError("Could not read the file as a GeoTIFF raster.") from e
    try:
        if src.count != 2:
            raise InputError(f"Expected 2 bands (VV, VH in dB); got {src.count}.")
        if src.dtypes[0] not in ("float32", "float64"):
            raise InputError(f"Expected floating-point backscatter in dB; got {src.dtypes[0]}.")
        if src.height * src.width > max_pixels:
            raise InputError(f"Scene too large ({src.height}x{src.width}); limit is {max_pixels:,} pixels.")
        k = max(1, int(np.ceil(max(src.height, src.width) / 1024)))  # cheap decimated read for a sanity check
        vv = src.read(1, out_shape=(max(1, src.height // k), max(1, src.width // k))).astype(np.float32)
        if src.nodata is not None:
            vv[vv == src.nodata] = np.nan
        vv[~np.isfinite(vv)] = np.nan
        check_backscatter(vv)
    except Exception:
        src.close()
        raise
    return src


def _read_strip(src, y: int, h: int) -> np.ndarray:
    from rasterio.windows import Window

    a = src.read(window=Window(0, y, src.width, h)).astype(np.float32)
    if src.nodata is not None:
        a[a == src.nodata] = np.nan
    a[~np.isfinite(a)] = np.nan
    return a


def map_scene(fm: _Mapper, path: str | Path, out_path: str | Path, overlap: int = 64, mc_samples: int = 20,
              threshold: float = 0.5, max_pixels: int = MAX_PIXELS, progress: bool = True,
              optical: str | Path | None = None) -> SceneSummary:
    """Map a large scene tile by tile and stream a 3-band uint8 GeoTIFF (water / prob x100 / unc x100).
    ``optical``: Sentinel-2 image (7 bands, floodmap.OPTICAL_BANDS) on exactly the same pixel grid."""
    import time

    import rasterio
    from rasterio.windows import Window

    t0 = time.perf_counter()
    src = open_scene(path, max_pixels)
    opt = None
    try:
        if optical is not None:
            opt = rasterio.open(optical)
            if opt.count != 7 or opt.shape != src.shape or opt.crs != src.crs or not opt.transform.almost_equals(src.transform, 0.5):
                raise InputError("The optical image must have 7 bands and the same size and position as the radar image.")
            k = max(1, max(opt.shape) // 1024)
            check_optical(opt.read(out_shape=(7, max(1, opt.height // k), max(1, opt.width // k))).astype(np.float32))
        H, W = src.height, src.width
        ys, xs = tile_starts(H, TILE, overlap), tile_starts(W, TILE, overlap)
        wgt = blend_weight(TILE, overlap)
        prof = {"crs": src.crs, "transform": src.transform, "height": H, "width": W}
        pa = pixel_area_m2(prof)
        acc_p = np.zeros((TILE, W), np.float32)
        acc_u = np.zeros((TILE, W), np.float32)
        acc_w = np.zeros((TILE, W), np.float32)
        n_water = n_valid = 0
        unc_sum = 0.0
        tiles = skipped = 0
        out_profile = {"driver": "GTiff", "height": H, "width": W, "count": 3, "dtype": "uint8", "crs": src.crs,
                       "transform": src.transform, "compress": "deflate", "tiled": True, "blockxsize": 256,
                       "blockysize": 256, "BIGTIFF": "IF_SAFER"}
        with rasterio.open(out_path, "w", **out_profile) as dst:
            for i, y in enumerate(ys):
                h = min(TILE, H - y)
                strip = _read_strip(src, y, h)
                if h < TILE or W < TILE:  # only for scenes smaller than one tile in a dimension
                    pad = np.full((2, TILE, max(W, TILE)), np.nan, np.float32)
                    pad[:, :h, :W] = strip
                    strip = pad
                look = None
                if opt is not None:
                    look = np.full((7, TILE, max(W, TILE)), np.nan, np.float32)
                    look[:, :h, :W] = opt.read(window=Window(0, y, W, h)).astype(np.float32)
                for x in xs:
                    chip = strip[:, :, x:x + TILE]
                    tiles += 1
                    if not np.isfinite(chip).all(0).any():
                        skipped += 1
                        continue
                    r = fm.predict(chip, None, mc_samples, threshold, **({} if look is None else
                                                                                    {"optical": look[:, :, x:x + TILE]}))
                    vw = wgt * r.valid
                    cw = min(TILE, W - x)
                    acc_p[:, x:x + cw] += (r.prob * vw)[:, :cw]
                    acc_u[:, x:x + cw] += (r.uncertainty * vw)[:, :cw]
                    acc_w[:, x:x + cw] += vw[:, :cw]
                # rows [y, next_y) are final now
                nxt = ys[i + 1] if i + 1 < len(ys) else min(y + TILE, H)
                r_end = nxt - y
                w_ = acc_w[:r_end]
                valid = w_ > 0
                prob = np.where(valid, acc_p[:r_end] / np.maximum(w_, 1e-12), 0.0)
                unc = np.where(valid, acc_u[:r_end] / np.maximum(w_, 1e-12), 0.0)
                water = (prob >= threshold) & valid
                n_water += int(water.sum())
                n_valid += int(valid.sum())
                unc_sum += float(unc[valid].sum())
                mask = np.where(valid, water.astype(np.uint8), 255).astype(np.uint8)
                block = np.stack([mask, np.round(prob * 100).astype(np.uint8), np.round(unc * 100).astype(np.uint8)])
                dst.write(block, window=Window(0, y, W, r_end))
                # shift the accumulators up by r_end rows
                for a in (acc_p, acc_u, acc_w):
                    a[:TILE - r_end] = a[r_end:].copy()
                    a[TILE - r_end:] = 0
                if progress:
                    print(f"\r  rows {nxt}/{H} ({100 * nxt / H:.0f}%)", end="", flush=True)
            dst.set_band_description(1, "water (1) / land (0) / nodata (255)")
            dst.set_band_description(2, "water probability x100")
            dst.set_band_description(3, "MC-dropout uncertainty x100")
            dst.update_tags(DISCLAIMER=DISCLAIMER, SOURCE="contains modified Copernicus Sentinel data",
                            TILING=f"{TILE}px tiles, {overlap}px overlap, linear blending")
        if progress:
            print()
    finally:
        src.close()
        if opt is not None:
            opt.close()
    return SceneSummary(H, W, tiles, skipped, n_water * pa / 1e6, n_valid * pa / 1e6,
                        unc_sum / max(n_valid, 1), time.perf_counter() - t0)
