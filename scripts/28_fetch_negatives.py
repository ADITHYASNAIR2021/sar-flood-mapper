"""Extra training chips from the web radar source (Planetary Computer Sentinel-1 RTC), two kinds:

  * hard negatives (`--kind neg`): landscapes with NO open water that SAR confuses with water (sand deserts, melting
    snow); label 0. Config `train.negatives` (run FULL_NEG).
  * JRC water chips (`--kind jrc`): coasts and lakes, many in deserts, labelled from JRC permanent water (occurrence
    >= 90 % -> water, < 5 % -> land, between -> ignored). Config `train.jrc_water` (run FULL_NEGJRC). Needed because
    negatives alone taught the student a shortcut: big dark areas from this source = land, so it missed the sea and
    real floods (docs/DEVIATIONS.md D32).

    python scripts/28_fetch_negatives.py [--kind neg|jrc|all]

Sites are other deserts / ranges than the held-out stress-test sites of scripts/27_stress_test.py (Grand Erg Oriental,
Taklamakan, Aletsch, Khumbu, Delhi), so those stay an independent check. Per site one Sentinel-1 RTC pass (30.72 km
box, Planetary Computer) is cut into 512x512 chips; a fixed random subset of fully valid chips is kept.
Label: 0 (land); -1 where JRC Global Surface Water occurrence >= 1 % (any water 1984-2021) or S1 is missing.
Teacher maps for KD (the student also distils on hand chips): p_t = 0, confident, cloud-free, valid where labelled.
Outputs: data/processed/neg/{NEG,JRC}_<site>_<k>.npz (s1, s1_lee, label), data/teacher/{NEG,JRC}_*.npz, and
data/splits/negatives.csv / jrc_water.csv. JRC water chips are kept only with 10-90 % water (mixed scenes).
Contains modified Copernicus Sentinel data.
"""
from __future__ import annotations

import argparse
import importlib.util
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from floodkd.speckle import lee_filter_s1  # noqa: E402

_spec = importlib.util.spec_from_file_location("stress", ROOT / "scripts" / "27_stress_test.py")
st = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(st)
ext, N = st.ext, st.N

Y = ("2024-01-01", "2024-12-31")
SITES = {  # name: lon, lat, search window, kind, chips kept
    "rub_al_khali": dict(lon=50.50, lat=20.50, window=Y, kind="sand desert", n=6),
    "namib_sand_sea": dict(lon=15.20, lat=-24.60, window=Y, kind="sand desert", n=6),
    "great_sandy_au": dict(lon=124.50, lat=-20.30, window=Y, kind="sand desert", n=6),
    "simpson_au": dict(lon=137.00, lat=-25.30, window=Y, kind="sand desert", n=6),
    "badain_jaran": dict(lon=102.20, lat=40.00, window=Y, kind="sand desert", n=6),
    "karakum": dict(lon=59.50, lat=39.50, window=Y, kind="sand desert", n=6),
    "nefud": dict(lon=41.50, lat=28.30, window=Y, kind="sand desert", n=6),
    "colorado_rockies": dict(lon=-106.60, lat=39.60, window=("2024-05-15", "2024-06-10"), kind="wet snow", n=4),
    "jotunheimen": dict(lon=8.30, lat=61.60, window=("2024-06-01", "2024-06-25"), kind="wet snow", n=4),
    "caucasus": dict(lon=42.60, lat=43.20, window=("2024-05-20", "2024-06-15"), kind="wet snow", n=4),
    "altai": dict(lon=87.50, lat=49.80, window=("2024-05-25", "2024-06-20"), kind="wet snow", n=4),
}
JRC_SITES = {  # coasts and lakes; seasons without ice
    "lake_nasser": dict(lon=32.90, lat=22.60, window=Y, kind="desert reservoir", n=4),
    "lake_powell": dict(lon=-110.90, lat=37.15, window=Y, kind="desert canyon reservoir", n=4),
    "oman_coast": dict(lon=58.40, lat=23.65, window=Y, kind="desert coast + mountains", n=4),
    "caspian_turkmen": dict(lon=53.00, lat=40.00, window=Y, kind="desert sea coast", n=4),
    "agadir_coast": dict(lon=-9.65, lat=30.40, window=Y, kind="arid coast + city", n=4),
    "jeddah_coast": dict(lon=39.15, lat=21.50, window=Y, kind="desert coast + city", n=4),
    "balkhash": dict(lon=74.80, lat=46.40, window=("2024-07-01", "2024-09-15"), kind="steppe lake", n=4),
    "finland_lakes": dict(lon=27.00, lat=62.00, window=("2024-07-01", "2024-08-31"), kind="boreal lakes", n=4),
}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--kind", choices=["neg", "jrc", "all"], default="all")
    a = ap.parse_args()
    for kind in (["neg", "jrc"] if a.kind == "all" else [a.kind]):
        fetch(kind)


def fetch(kind: str) -> None:
    sites, prefix = (SITES, "NEG") if kind == "neg" else (JRC_SITES, "JRC")
    proc, tdir = ROOT / "data" / "processed" / "neg", ROOT / "data" / "teacher"
    proc.mkdir(parents=True, exist_ok=True)
    tk = ext._token("sentinel-1-rtc")
    rng = np.random.default_rng(2024)
    rows = []
    for name, site in sites.items():
        print(name, flush=True)
        try:
            crs, tr, bb = ext._grid(site)
            items = st._pick(site, crs, tr, bb)
            s1 = ext._s1(items, crs, tr, tk)
            occ = st._occurrence(crs, tr, bb)
        except Exception as e:  # noqa: BLE001 - a site without coverage is skipped, the others still count
            print(f"  skipped: {type(e).__name__}: {e}")
            continue
        date = items[0]["properties"]["datetime"][:10]
        cells = [(y, x) for y in range(0, N, 512) for x in range(0, N, 512)]
        kept = 0
        for i in rng.permutation(len(cells)):
            y, x = cells[i]
            a = s1[:, y:y + 512, x:x + 512]
            if not np.isfinite(a).all():
                continue
            o = occ[y:y + 512, x:x + 512]
            if kind == "neg":
                label = np.where((o >= 1) & (o != 255), -1, 0).astype(np.int8)
            else:
                label = np.full(o.shape, -1, np.int8)
                label[o < 5], label[(o >= 90) & (o != 255)] = 0, 1
                if not 0.1 <= (label == 1).mean() <= 0.9:
                    continue
            cid = f"{prefix}_{name}_{kept}"
            np.savez_compressed(proc / f"{cid}.npz", s1=a.astype(np.float16), label=label,
                                s1_lee=lee_filter_s1(a, 7).astype(np.float16))
            z = np.zeros((512, 512), np.uint8)
            np.savez_compressed(tdir / f"{cid}.npz", p_t=np.where(label == 1, 255, 0).astype(np.uint8),
                                c_t=np.full_like(z, 255), cloud=z, s2_valid=label != -1)
            rows.append({"chip_id": cid, "site": name, "kind": site["kind"], "s1_date": date, "lon": site["lon"],
                         "lat": site["lat"], "vv_median_db": round(float(np.median(a[0])), 2),
                         "water_pct": round(100 * float((label == 1).mean()), 2),
                         "ignored_pct": round(100 * float((label == -1).mean()), 2)})
            kept += 1
            if kept == site["n"]:
                break
        print(f"  {date}: kept {kept} chips, VV median {np.nanmedian(s1[0]):.2f} dB", flush=True)
    out = ROOT / "data" / "splits" / ("negatives.csv" if kind == "neg" else "jrc_water.csv")
    pd.DataFrame(rows).to_csv(out, index=False)
    print(f"-> {len(rows)} chips, {out}")


if __name__ == "__main__":
    main()
