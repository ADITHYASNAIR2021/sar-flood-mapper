"""Follow-up Tier 3: auxiliary inputs per chip - terrain (Copernicus DEM GLO-30) and permanent water (JRC Global
Surface Water occurrence 1984-2021), warped onto each chip's own 512x512 grid.

    python scripts/26_fetch_aux.py [--workers 12]

Source: Microsoft Planetary Computer (`cop-dem-glo-30`, `jrc-gsw`; no account, anonymous SAS tokens). Both layers are
static (they do not depend on the flood date), so they are legitimate inputs at inference time and leak no label.
Writes data/aux_static/{train,valid,test,bolivia,weak}/{chip_id}.npz with dem (float16, metres) and occ (uint8, % of time
water). Features derived from them (height above local low, slope) are computed in floodkd.transforms.
"""
from __future__ import annotations

import argparse
import json
import math
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed

import _common  # noqa: F401
import numpy as np
import pandas as pd
import rasterio
import rasterio.warp
from rasterio.enums import Resampling
from rasterio.vrt import WarpedVRT

from floodkd.io import load_splits
from floodkd.utils import ROOT

STAC = "https://planetarycomputer.microsoft.com/api/stac/v1/search"
_tok: dict[str, tuple[str, float]] = {}


def fetch_json(req, tries: int = 5):
    """urlopen + json with retries (transient DNS / HTTP errors)."""
    for i in range(tries):
        try:
            return json.load(urllib.request.urlopen(req, timeout=120))
        except Exception:  # noqa: BLE001
            if i == tries - 1:
                raise
            time.sleep(5 * (i + 1))


def token(coll: str) -> str:
    t = _tok.get(coll)
    if t is None or time.time() - t[1] > 1800:  # refresh every 30 min
        url = f"https://planetarycomputer.microsoft.com/api/sas/v1/token/{coll}"
        _tok[coll] = (fetch_json(url)["token"], time.time())
    return _tok[coll][0]


def search(coll: str, bbox: list[float]) -> list[dict]:
    body = {"collections": [coll], "bbox": bbox, "limit": 100}
    req = urllib.request.Request(STAC, data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    return fetch_json(req)["features"]


def chip_jobs() -> list[tuple[str, str, object]]:
    """(split, chip_id, S1 path) for every hand-labelled chip and every weak chip in the filtered pool."""
    raw = ROOT / "data" / "raw"
    jobs = []
    for split, ids in load_splits(ROOT / "data" / "splits").items():
        jobs += [(split, c, raw / "HandLabeled" / "S1Hand" / f"{c}_S1Hand.tif") for c in ids]
    for c in pd.read_csv(ROOT / "data" / "splits" / "weak_pool_after_filter.csv").chip_id:
        jobs.append(("weak", c, raw / "WeaklyLabeled" / "S1Weak" / f"{c}_S1Weak.tif"))
    return jobs


class Index:
    """Items per grid cell (1 deg for the DEM, 10 deg for JRC), fetched once."""

    def __init__(self, coll: str, cell: float) -> None:
        self.coll, self.cell, self.cache = coll, cell, {}

    def items(self, b: tuple[float, float, float, float]) -> list[dict]:
        out = {}
        for x in range(math.floor(b[0] / self.cell), math.floor(b[2] / self.cell) + 1):
            for y in range(math.floor(b[1] / self.cell), math.floor(b[3] / self.cell) + 1):
                key = (x, y)
                if key not in self.cache:
                    eps = 1e-6
                    self.cache[key] = search(self.coll, [x * self.cell + eps, y * self.cell + eps,
                                                         (x + 1) * self.cell - eps, (y + 1) * self.cell - eps])
                for f in self.cache[key]:
                    fb = f["bbox"]
                    if fb[0] < b[2] and fb[2] > b[0] and fb[1] < b[3] and fb[3] > b[1]:
                        out[f["id"]] = f
        return list(out.values())


def warp(items: list[dict], asset: str, coll: str, crs, tr, h: int, w: int, nodata: float, resampling) -> np.ndarray:
    out = np.full((h, w), np.nan, np.float32)
    for f in items:
        with rasterio.open(f["assets"][asset]["href"] + "?" + token(coll)) as src, \
                WarpedVRT(src, crs=crs, transform=tr, width=w, height=h, resampling=resampling,
                          src_nodata=src.nodata if src.nodata is not None else nodata, nodata=np.nan) as v:
            a = v.read(1, out_dtype="float32")
        m = np.isnan(out) & np.isfinite(a)
        out[m] = a[m]
    return out


def one(job, dem_idx: Index, jrc_idx: Index) -> str:
    split, cid, s1 = job
    out = ROOT / "data" / "aux_static" / split / f"{cid}.npz"
    if out.exists():
        return "skip"
    with rasterio.open(s1) as src:
        crs, tr, h, w, b = src.crs, src.transform, src.height, src.width, src.bounds
    bb = rasterio.warp.transform_bounds(crs, "EPSG:4326", *b) if crs.to_epsg() != 4326 else tuple(b)
    dem = warp(dem_idx.items(bb), "data", "cop-dem-glo-30", crs, tr, h, w, -32767, Resampling.bilinear)
    occ = warp(jrc_idx.items(bb), "occurrence", "jrc-gsw", crs, tr, h, w, 255, Resampling.bilinear)
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out, dem=np.nan_to_num(dem, nan=0).astype(np.float16),
                        occ=np.clip(np.nan_to_num(occ, nan=0), 0, 100).astype(np.uint8),
                        dem_valid=np.isfinite(dem))
    return "ok"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--workers", type=int, default=12)
    args = ap.parse_args()
    jobs = chip_jobs()
    dem_idx, jrc_idx = Index("cop-dem-glo-30", 1.0), Index("jrc-gsw", 10.0)
    token("cop-dem-glo-30"), token("jrc-gsw")
    for j in jobs[:1]:  # warm the indexes single-threaded
        one(j, dem_idx, jrc_idx)
    counts: dict[str, int] = {}
    t0 = time.time()
    with ThreadPoolExecutor(args.workers) as ex:
        futs = {ex.submit(one, j, dem_idx, jrc_idx): j for j in jobs}
        for i, f in enumerate(as_completed(futs), 1):
            try:
                r = f.result()
            except Exception as e:  # noqa: BLE001 - report and continue; rerun fills gaps
                r = "error"
                print(f"error {futs[f][1]}: {type(e).__name__}: {e}", flush=True)
            counts[r] = counts.get(r, 0) + 1
            if i % 250 == 0:
                print(f"{i}/{len(jobs)} {counts} {(time.time() - t0) / 60:.1f} min", flush=True)
    print(f"done {counts} in {(time.time() - t0) / 60:.1f} min")


if __name__ == "__main__":
    main()
