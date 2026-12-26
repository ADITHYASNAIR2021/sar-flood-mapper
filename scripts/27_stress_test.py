"""Stress tests on landscapes Sen1Floods11 does not cover, all WITHOUT a flood: dry sand, steep glaciated mountains,
wet snow and a dense city. Anything the model calls water away from known permanent water is a false alarm.

    python scripts/27_stress_test.py fetch   [--sites ...]   # Sentinel-1 RTC + JRC water occurrence, 30.7 km boxes
    python scripts/27_stress_test.py map     [--sites ...]   # tiled INT8 model, MC-dropout 20 (app/tiling.py)
    python scripts/27_stress_test.py score                   # table results/tables/t11_stress.csv + figure

Reference: JRC Global Surface Water occurrence 1984-2021 (Pekel et al. 2016, Microsoft Planetary Computer `jrc-gsw`).
"Dry land" = occurrence < 5 %; "permanent water" = occurrence >= 90 %. A false alarm is predicted water on dry land.
The same VV < -18 dB threshold baseline as in scripts/24_external_case_study.py is scored alongside. Planetary Computer
access needs no account (anonymous SAS tokens). Contains modified Copernicus Sentinel data.
"""
from __future__ import annotations

import argparse
import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd
import rasterio

ROOT = Path(__file__).resolve().parents[1]
_spec = importlib.util.spec_from_file_location("ext", ROOT / "scripts" / "24_external_case_study.py")
ext = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(ext)  # shares the STAC / warping helpers and the 30.72 km grid (also puts app/ on the path)
N = ext.N

# lon, lat, search window for one Sentinel-1 pass with full box coverage, place, what makes it hard for SAR
SITES = {
    "sahara_dunes": dict(lon=7.80, lat=30.80, window=("2024-01-01", "2024-12-31"), place="Grand Erg Oriental, Algeria",
                         kind="dry sand dunes (radar-dark, water look-alike)"),
    "taklamakan_dunes": dict(lon=83.00, lat=39.00, window=("2024-04-01", "2024-10-31"), place="Taklamakan, China",
                             kind="dry sand dunes"),
    "himalaya_khumbu": dict(lon=86.85, lat=27.95, window=("2023-11-01", "2023-12-31"), place="Khumbu / Everest, Nepal",
                            kind="steep terrain, radar shadow, glaciers"),
    "alps_wet_snow": dict(lon=8.05, lat=46.45, window=("2024-05-20", "2024-06-20"), place="Aletsch, Swiss Alps",
                          kind="melting (wet) snow, glaciers"),
    "delhi_city": dict(lon=77.21, lat=28.63, window=("2024-04-01", "2024-05-15"), place="New Delhi, India",
                       kind="dense city, dry season"),
}
DATA, RES_DIR = ROOT / "data" / "external" / "stress", ROOT / "results" / "external" / "stress"


def _pick(site: dict, crs: str, tr, bb: list[float]) -> list[dict]:
    """The earliest pass (one date, one relative orbit) whose footprints cover >= 98 % of the box (else the best one)."""
    from rasterio.warp import transform
    from shapely.geometry import Polygon, shape
    from shapely.ops import unary_union

    a, b = site["window"]
    feats = ext._post({"collections": ["sentinel-1-rtc"], "bbox": bb, "limit": 200,
                       "datetime": f"{a}T00:00:00Z/{b}T23:59:59Z"})
    x0, y1 = tr.c, tr.f
    xs, ys = [x0, x0 + N * 10, x0 + N * 10, x0], [y1, y1, y1 - N * 10, y1 - N * 10]
    lon, lat = transform(crs, "EPSG:4326", xs, ys)
    box = Polygon(zip(lon, lat))
    groups: dict[tuple, list[dict]] = {}
    for f in feats:
        p = f["properties"]
        groups.setdefault((p["datetime"][:10], p.get("sat:relative_orbit")), []).append(f)
    cov = {k: unary_union([shape(f["geometry"]) for f in v]).intersection(box).area / box.area for k, v in groups.items()}
    if not cov:
        raise RuntimeError(f"no Sentinel-1 RTC pass in {a}..{b}")
    full = sorted(k for k, c in cov.items() if c >= 0.98)
    key = full[0] if full else max(cov, key=cov.get)
    print(f"  {len(groups)} passes, picked {key} (box coverage {100 * cov[key]:.1f} %)")
    return groups[key]


def _occurrence(crs: str, tr, bb: list[float]) -> np.ndarray:
    from rasterio.enums import Resampling
    from rasterio.vrt import WarpedVRT

    tk = ext._token("jrc-gsw")
    out = np.full((N, N), 255, np.uint8)
    for f in ext._post({"collections": ["jrc-gsw"], "bbox": bb, "limit": 10}):
        def read(href=f["assets"]["occurrence"]["href"] + "?" + tk):
            with rasterio.open(href) as src, WarpedVRT(src, crs=crs, transform=tr, width=N, height=N, nodata=255,
                                                       resampling=Resampling.nearest) as v:
                return v.read(1)
        a = ext._retry(read)
        take = (out == 255) & (a != 255)
        out[take] = a[take]
    return out


def fetch(names: list[str]) -> None:
    tk = ext._token("sentinel-1-rtc")
    for name in names:
        site = SITES[name]
        print(name, flush=True)
        crs, tr, bb = ext._grid(site)
        items = _pick(site, crs, tr, bb)
        d = DATA / name
        d.mkdir(parents=True, exist_ok=True)
        prof = dict(driver="GTiff", height=N, width=N, crs=crs, transform=tr, compress="deflate", tiled=True)
        s1 = ext._s1(items, crs, tr, tk)
        with rasterio.open(d / "s1.tif", "w", count=2, dtype="float32", **prof) as dst:
            dst.write(s1)
            dst.update_tags(DATE=items[0]["properties"]["datetime"][:10], SOURCE=";".join(f["id"] for f in items),
                            LICENSE="contains modified Copernicus Sentinel data")
        with rasterio.open(d / "occurrence.tif", "w", count=1, dtype="uint8", nodata=255, **prof) as dst:
            dst.write(_occurrence(crs, tr, bb)[None])
        print(f"  valid {100 * np.isfinite(s1).all(0).mean():.1f} %, VV median {np.nanmedian(s1[0]):.2f} dB", flush=True)


def run_map(names: list[str]) -> None:
    from floodmap import FloodMapper
    from tiling import map_scene

    fm = FloodMapper(threads=6)
    for name in names:
        (RES_DIR / name).mkdir(parents=True, exist_ok=True)
        s = map_scene(fm, DATA / name / "s1.tif", RES_DIR / name / "water.tif", mc_samples=20, progress=False)
        print(f"{name}: water {s.water_km2:.1f} km2 of {s.valid_km2:.1f} km2, {s.seconds:.0f}s", flush=True)


def score(names: list[str]) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from floodmap import UNSURE_BELOW, confidence_to_entropy

    rows, done = [], [n for n in names if (RES_DIR / n / "water.tif").exists()]
    fig, axes = plt.subplots(len(done), 3, figsize=(11, 3.6 * len(done)), squeeze=False)
    for r, name in enumerate(done):
        site = SITES[name]
        with rasterio.open(DATA / name / "s1.tif") as src:
            s1, date = src.read(), src.tags().get("DATE")
        with rasterio.open(DATA / name / "occurrence.tif") as src:
            occ = src.read(1)
        with rasterio.open(RES_DIR / name / "water.tif") as src:
            w, unc = src.read(1), src.read(3) / 100.0
        valid = (w != 255) & (occ != 255) & np.isfinite(s1).all(0)
        land, perm = valid & (occ < 5), valid & (occ >= 90)
        pred, thr = (w == 1) & valid, (s1[0] < -18) & valid
        fa = pred & land
        km2 = 1e-4  # 10 m pixels
        rows.append({
            "site": name, "place": site["place"], "challenge": site["kind"], "s1_date": date,
            "valid_km2": round(valid.sum() * km2, 1), "dry_land_km2": round(land.sum() * km2, 1),
            "perm_water_km2": round(perm.sum() * km2, 2),
            "student_water_km2": round(pred.sum() * km2, 2),
            "student_false_alarm_pct_of_dry_land": round(100 * fa.sum() / max(land.sum(), 1), 3),
            "threshold_false_alarm_pct_of_dry_land": round(100 * (thr & land).sum() / max(land.sum(), 1), 3),
            "student_perm_water_recall": round(float((pred & perm).sum() / perm.sum()), 3) if perm.sum() > 5000 else None,
            "mean_unc_false_alarm": round(float(unc[fa].mean()), 3) if fa.any() else None,
            "mean_unc_dry_land": round(float(unc[land].mean()), 3),
            "false_alarm_share_flagged_uncertain": round(float((unc[fa] > confidence_to_entropy(UNSURE_BELOW)).mean()), 3) if fa.any() else None,
        })
        k = 4
        vv = np.nan_to_num(np.clip((s1[0, ::k, ::k] + 25) / 25, 0, 1))
        rgb = np.repeat(vv[..., None], 3, -1) * 0.85
        rgb[pred[::k, ::k]] = [0.84, 0.37, 0.0]                  # predicted water = false alarm here (orange)
        rgb[(occ >= 50)[::k, ::k] & valid[::k, ::k]] = [0.0, 0.45, 0.70]   # known water (blue)
        axes[r, 0].imshow(vv, cmap="gray")
        axes[r, 0].set_title(f"{site['place']} - SAR VV ({date})", fontsize=9)
        axes[r, 1].imshow(rgb)
        axes[r, 1].set_title(f"model water: {rows[-1]['student_false_alarm_pct_of_dry_land']:.2f} % of dry land "
                             "(orange)\nblue = JRC water", fontsize=9)
        axes[r, 2].imshow(unc[::k, ::k], cmap="magma", vmin=0, vmax=1)
        axes[r, 2].set_title(f"uncertainty - {site['kind']}", fontsize=9)
        for a in axes[r]:
            a.axis("off")
    out = ROOT / "results" / "tables" / "t11_stress.csv"
    pd.DataFrame(rows).to_csv(out, index=False)
    fig.tight_layout()
    fig.savefig(ROOT / "results" / "figures" / "stress_tests.png", dpi=110)
    print(pd.DataFrame(rows).drop(columns=["place", "challenge"]).to_string(index=False))
    print("->", out)


APP_SAMPLES = {"sahara_dunes": "stress_sahara_dunes.tif", "alps_wet_snow": "stress_alps_snow.tif"}


def samples(names: list[str]) -> None:
    """Cut 512x512 look-alike chips (offset 1280, 1280) for the app gallery: app/samples/stress_*.tif."""
    import rasterio
    from rasterio.windows import Window

    out_dir = ROOT / "app" / "samples"
    for name, fname in APP_SAMPLES.items():
        src_p = ROOT / "data" / "external" / "stress" / name / "s1.tif"
        if name not in names or not src_p.exists():
            continue
        with rasterio.open(src_p) as src:
            w = Window(1280, 1280, 512, 512)
            arr, prof = src.read(window=w), src.profile.copy()
            prof.update(width=512, height=512, transform=src.window_transform(w), compress="deflate", tiled=False)
            for k in ("blockxsize", "blockysize"):
                prof.pop(k, None)
        with rasterio.open(out_dir / fname, "w", **prof) as dst:
            dst.write(arr)
        print("->", out_dir / fname)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("step", choices=["fetch", "map", "score", "samples", "all"])
    ap.add_argument("--sites", nargs="+", default=list(SITES), choices=list(SITES))
    a = ap.parse_args()
    for step in (["fetch", "map", "score", "samples"] if a.step == "all" else [a.step]):
        {"fetch": fetch, "map": run_map, "score": score, "samples": samples}[step](a.sites)


if __name__ == "__main__":
    main()
