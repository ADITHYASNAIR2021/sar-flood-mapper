"""Torch-free inference core for the SAR flood mapper (ONNX Runtime + numpy + rasterio).

Used by the Gradio demo (app/demo.py) and the batch CLI (app/cli.py). Implements the input validation
rules of spec Section 19.3 and the exact single-pass MC-dropout of floodkd.uncertainty:
the decoder features are computed once by the INT8 features model, per-channel contributions of the
linear 3x3 head are formed, and each MC sample is a channel-masked sum of those maps.
"""
from __future__ import annotations

import json
import os
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import onnxruntime as ort
from scipy.ndimage import correlate

MODEL_DIR = Path(os.environ.get("FLOOD_MODEL_DIR", Path(__file__).resolve().parent / "model"))
MAX_BYTES = 20 * 2**20
ALLOWED_EXT = {".tif", ".tiff"}
DISCLAIMER = "Research prototype. Not for operational flood decisions."
OPTICAL_BANDS = ("B02", "B03", "B04", "B8A", "B11", "B12", "SCL")   # band order of an optional Sentinel-2 image
# SCL classes where the photo is not used: no data, saturated, cloud shadow, clouds, cirrus, snow (the photo model takes snow for water)
NOT_CLEAR = (0, 1, 3, 8, 9, 10, 11)
UNSURE_BELOW = 0.80   # a pixel is marked "unsure" when the model is less than 80 % confident in its answer


class InputError(ValueError):
    """Raised for files that fail validation; the message is safe to show to users."""


@dataclass
class FloodResult:
    prob: np.ndarray          # (H, W) calibrated water probability
    water: np.ndarray         # (H, W) bool water mask (valid pixels only)
    uncertainty: np.ndarray   # (H, W) predictive entropy / ln2 in [0, 1]  (zeros if disabled)
    valid: np.ndarray         # (H, W) bool, finite SAR
    water_km2: float
    valid_km2: float
    pixel_area_m2: float
    seconds: float
    mc_samples: int
    optical: np.ndarray | None = None   # (H, W) bool, pixels where a clear optical image was used too


def confidence_to_entropy(conf: float) -> float:
    """Normalised binary entropy (0..1, the unit of FloodResult.uncertainty) of a pixel with this confidence.

    "Less than 80 % confident" = water probability between 0.2 and 0.8 = entropy above 0.722 (0.5 nats).
    """
    c = float(np.clip(conf, 0.5, 1 - 1e-9))
    return float(-(c * np.log2(c) + (1 - c) * np.log2(1 - c)))


# --------------------------------------------------------------------------- validation / IO
def check_backscatter(vv: np.ndarray) -> None:
    """Raise InputError unless VV looks like decibels (catches linear power, which would silently map wrong)."""
    if not np.isfinite(vv).any():
        raise InputError("The image contains no valid pixels.")
    if np.nanmin(vv) >= 0:
        raise InputError("All VV values are positive, so this looks like linear power, not decibels. "
                         "Convert it first: dB = 10 * log10(value).")
    if not -60 <= np.nanmedian(vv) <= 10:
        raise InputError("Values do not look like Sentinel-1 backscatter in dB (expected roughly -40..+10).")


def validate_and_read(path: str | Path) -> tuple[np.ndarray, dict]:
    """Validate an uploaded Sentinel-1 chip and return (2, 512, 512) float32 dB + raster profile.

    Rules (spec 19.3): .tif/.tiff only, <= 20 MB, 2 bands, float32, 512x512. Content is only read as raster
    data; nothing from the file is executed or used as a path.
    """
    import rasterio
    from rasterio.errors import RasterioIOError

    p = Path(path)
    if p.suffix.lower() not in ALLOWED_EXT:
        raise InputError("Only GeoTIFF files (.tif / .tiff) are accepted.")
    if p.stat().st_size > MAX_BYTES:
        raise InputError("File is larger than 20 MB.")
    try:
        with rasterio.open(p) as src:
            if src.count != 2:
                raise InputError(f"Expected 2 bands (VV, VH in dB); got {src.count}.")
            if src.dtypes[0] != "float32":
                raise InputError(f"Expected float32 backscatter in dB; got {src.dtypes[0]}.")
            if (src.height, src.width) != (512, 512):
                raise InputError(f"Expected a 512x512 chip; got {src.height}x{src.width}. Larger scenes: use the "
                                 "command-line tool, python app/cli.py scene.tif --out out/")
            arr = src.read().astype(np.float32)
            profile = {"crs": src.crs, "transform": src.transform, "height": src.height, "width": src.width}
    except InputError:
        raise
    except (RasterioIOError, Exception) as e:  # noqa: BLE001 - never leak internals
        raise InputError("Could not read the file as a GeoTIFF raster.") from e
    arr[~np.isfinite(arr)] = np.nan
    check_backscatter(arr[0])
    return arr, profile


def split_optical(a: np.ndarray, profile: dict | None = None) -> tuple[np.ndarray, np.ndarray]:
    """7-band Sentinel-2 L2A array (OPTICAL_BANDS, digital numbers) -> (6 reflectance bands, clear-pixel mask)."""
    s2, scl = a[:6].astype(np.float32) * 1e-4, a[6]
    clear = np.isfinite(a).all(0) & ~np.isin(np.nan_to_num(scl), NOT_CLEAR) & (np.nan_to_num(s2) > 0).any(0)
    return s2, clear


def validate_optical(path: str | Path) -> tuple[np.ndarray, dict]:
    """Validate an optional Sentinel-2 L2A chip and return its 7 bands (float32) + raster profile."""
    import rasterio

    p = Path(path)
    if p.suffix.lower() not in ALLOWED_EXT:
        raise InputError("Optical image: only GeoTIFF files (.tif / .tiff) are accepted.")
    if p.stat().st_size > MAX_BYTES:
        raise InputError("Optical image: the file is larger than 20 MB.")
    try:
        with rasterio.open(p) as src:
            if src.count != 7:
                raise InputError(f"Optical image: expected 7 bands ({', '.join(OPTICAL_BANDS)}); got {src.count}.")
            if (src.height, src.width) != (512, 512):
                raise InputError(f"Optical image: expected 512x512 pixels; got {src.height}x{src.width}.")
            a = src.read().astype(np.float32)
            profile = {"crs": src.crs, "transform": src.transform, "height": src.height, "width": src.width}
    except InputError:
        raise
    except Exception as e:  # noqa: BLE001 - never leak internals
        raise InputError("Optical image: could not read the file as a GeoTIFF raster.") from e
    check_optical(a)
    return a, profile


def check_optical(a: np.ndarray) -> None:
    """Raise InputError unless the 7 bands look like Sentinel-2 digital numbers plus the SCL class band."""
    scl = a[6][np.isfinite(a[6])]
    if not scl.size or scl.max() > 11 or (scl != np.round(scl)).any():
        raise InputError("Optical image: band 7 must be the scene classification (SCL, whole numbers 0 to 11).")
    top = np.nanpercentile(a[:6], 99)
    if not 50 <= top <= 30000:
        raise InputError("Optical image: bands 1 to 6 must be Sentinel-2 L2A digital numbers (reflectance x 10000).")


def centre_lat_lon(profile: dict | None) -> tuple[float, float] | None:
    """(latitude, longitude) of the chip centre, or None without a usable georeference."""
    if not profile or profile.get("transform") is None or profile.get("crs") is None:
        return None
    from rasterio.warp import transform

    x, y = profile["transform"] * (profile["width"] / 2, profile["height"] / 2)
    try:
        lon, lat = transform(profile["crs"], "EPSG:4326", [x], [y])
    except Exception:  # noqa: BLE001 - an exotic CRS only costs us the map link
        return None
    ok = np.isfinite([lat[0], lon[0]]).all() and abs(lat[0]) <= 90 and abs(lon[0]) <= 180
    return (float(lat[0]), float(lon[0])) if ok else None


def pixel_area_m2(profile: dict | None) -> float:
    """Pixel area from the georeference; 100 m^2 (10 m pixels) if unknown."""
    if not profile or profile.get("transform") is None:
        return 100.0
    t, crs = profile["transform"], profile.get("crs")
    dx, dy = abs(t.a), abs(t.e)
    if crs is not None and crs.is_geographic:
        lat = t.f - dy * profile["height"] / 2
        return float(dx * 111_320.0 * np.cos(np.radians(lat)) * dy * 110_574.0)
    return float(dx * dy)


# --------------------------------------------------------------------------- model
class FloodMapper:
    def __init__(self, model_dir: str | Path = MODEL_DIR, threads: int | None = None) -> None:
        d = Path(model_dir)
        self.stats = json.loads((d / "stats.json").read_text())
        so = ort.SessionOptions()
        if threads:
            so.intra_op_num_threads = threads
        prov = ["CPUExecutionProvider"]
        self.main = ort.InferenceSession(str(d / "student_int8.onnx"), so, providers=prov)
        fe = d / "student_features_int8.onnx"
        self.feat = ort.InferenceSession(str(fe), so, providers=prov) if fe.exists() else None
        h = np.load(d / "head.npz") if (d / "head.npz").exists() else None
        self.head = None if h is None else {k: h[k] for k in h.files}
        op = d / "optical.onnx"  # optional second network for a clear Sentinel-2 image
        self.opt = ort.InferenceSession(str(op), so, providers=prov) if op.exists() else None
        self.opt_stats = json.loads((d / "stats_s2.json").read_text()) if self.opt else {}
        self.opt_weight = float(json.loads((d / "fusion.json").read_text())["w"]) if self.opt else 0.0
        info = d / "card.json"
        self.card = json.loads(info.read_text()) if info.exists() else {}

    def encode(self, s1_db: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        vv, vh = s1_db[0], s1_db[1]
        finite = np.isfinite(vv) & np.isfinite(vh)

        def n(a, s):
            return (np.clip(a, s["p1"], s["p99"]) - s["mean"]) / s["std"]

        x = np.stack([n(vv, self.stats["VV"]), n(vh, self.stats["VH"]), n(vv - vh, self.stats["VV-VH"])])
        x[:, ~finite] = 0
        x[~np.isfinite(x)] = 0
        return x[None].astype(np.float32), finite

    def mc_uncertainty(self, x: np.ndarray, n: int, seed: int = 0) -> np.ndarray:
        """Exact MC-dropout entropy (normalised to [0,1]) from one INT8 features pass."""
        f = self.feat.run(None, {"sar": x})[0][0]  # (C, H, W)
        w, b = self.head["weight"][0], float(self.head["bias"][0])  # (C, k, k)
        p, t = float(self.head["p"]), float(self.head["temperature"])
        k = np.stack([correlate(f[c], w[c], mode="constant") for c in range(f.shape[0])])  # (C, H, W)
        rng = np.random.default_rng(seed)
        keep = (rng.random((n, f.shape[0])) >= p).astype(np.float32) / (1 - p)
        acc = np.zeros(f.shape[1:], np.float32)
        for s in range(n):
            z = np.tensordot(keep[s], k, axes=1) + b
            acc += 1 / (1 + np.exp(-z / t))
        m = np.clip(acc / n, 1e-6, 1 - 1e-6)
        return (-(m * np.log(m) + (1 - m) * np.log(1 - m)) / np.log(2)).astype(np.float32)

    def optical_logits(self, x: np.ndarray) -> np.ndarray:
        """Raw output of the photo network; zerogpu.py replaces this on a Hugging Face ZeroGPU Space."""
        return self.opt.run(None, {"sar": x})[0]

    def optical_prob(self, s2: np.ndarray, clear: np.ndarray) -> np.ndarray:
        """Water probability of the optical network; only meaningful where ``clear``."""
        m, s = (np.asarray(self.opt_stats[k], np.float32)[:, None, None] for k in ("mean", "std"))
        x = (np.clip(np.nan_to_num(s2), 0, 1) - m) / s
        x[:, ~np.isfinite(s2).all(0)] = 0
        return 1 / (1 + np.exp(-self.optical_logits(x[None].astype(np.float32))[0, 0]))

    def predict(self, s1_db: np.ndarray, profile: dict | None = None, mc_samples: int = 20,
                threshold: float = 0.5, optical: np.ndarray | None = None) -> FloodResult:
        """Map one chip. ``optical`` = 7 Sentinel-2 bands of the same pixels: where they are clear, the photo
        network decides (weight w = 1 in fusion.json, scripts/35_fusion.py); everywhere else the radar network does."""
        t0 = time.perf_counter()
        x, valid = self.encode(s1_db)
        z = self.main.run(None, {"sar": x})[0][0, 0]  # temperature already folded into the graph
        prob = 1 / (1 + np.exp(-z))
        unc = np.zeros_like(prob)
        if mc_samples > 0 and self.feat is not None and self.head is not None:
            unc = self.mc_uncertainty(x, mc_samples)
        used = None
        if optical is not None and self.opt is not None:
            s2, clear = split_optical(optical)
            used = clear & valid
            if used.any():
                fused = self.opt_weight * self.optical_prob(s2, clear) + (1 - self.opt_weight) * prob
                prob = np.where(used, fused, prob)
                q = np.clip(prob, 1e-6, 1 - 1e-6)
                if mc_samples > 0:  # for two networks the uncertainty is the entropy of their average
                    unc = np.where(used, -(q * np.log2(q) + (1 - q) * np.log2(1 - q)), unc).astype(np.float32)
        water = (prob >= threshold) & valid
        pa = pixel_area_m2(profile)
        return FloodResult(prob=prob, water=water, uncertainty=unc * valid, valid=valid,
                           water_km2=float(water.sum() * pa / 1e6), valid_km2=float(valid.sum() * pa / 1e6),
                           pixel_area_m2=pa, seconds=time.perf_counter() - t0,
                           mc_samples=mc_samples if self.feat is not None else 0, optical=used)


def write_geotiff(res: FloodResult, profile: dict, path: str | Path) -> None:
    """3-band GeoTIFF: water mask (uint8, 255 = no data), probability x100, uncertainty x100."""
    import rasterio

    mask = np.where(res.valid, res.water.astype(np.uint8), 255).astype(np.uint8)
    data = np.stack([mask, np.round(res.prob * 100).astype(np.uint8), np.round(res.uncertainty * 100).astype(np.uint8)])
    with rasterio.open(path, "w", driver="GTiff", height=data.shape[1], width=data.shape[2], count=3, dtype="uint8",
                       crs=profile.get("crs"), transform=profile.get("transform"), compress="deflate") as dst:
        dst.write(data)
        dst.set_band_description(1, "water (1) / land (0) / nodata (255)")
        dst.set_band_description(2, "water probability x100")
        dst.set_band_description(3, "MC-dropout uncertainty x100")
        dst.update_tags(DISCLAIMER=DISCLAIMER, SOURCE="contains modified Copernicus Sentinel data")
