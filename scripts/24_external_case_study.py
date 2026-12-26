"""Case studies on UNSEEN floods (not in Sen1Floods11, all after 2020), radar-only student vs an optical reference.

    python scripts/24_external_case_study.py fetch   [--events porto_alegre_2024 ...]   # 30.7 km boxes from the web
    python scripts/24_external_case_study.py map     [--events ...]                      # tiled INT8 model (app/tiling.py)
    python scripts/24_external_case_study.py s2bands [--events ...]                      # 6 optical bands for the teacher
    .venv-teacher/Scripts/python scripts/24_external_case_study.py teacher                # Prithvi on the same boxes
    python scripts/24_external_case_study.py compare [--events ...]                      # scores, figures, table

Data: Microsoft Planetary Computer (no account; anonymous SAS tokens): `sentinel-1-rtc` (flood date and a normal date
on the same relative orbit) and `sentinel-2-l2a` (reference, close to the flood date). RTC gamma0 (linear) is converted
to dB with a fixed cos(37 deg) factor as an approximation of the sigma0 used in training (docs/DEVIATIONS.md D26).
Reference water = MNDWI > 0 on pixels the L2A scene classification marks as clear. This is an approximate reference
(different day, optical index errors), not expert labels: results are case studies, not benchmark scores. Events
without any clear optical image (monsoon) are mapped and reported without a score.
Contains modified Copernicus Sentinel data (2019-2026).
"""
from __future__ import annotations

import argparse
import json
import socket
import sys
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd
import rasterio

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "app"))
STAC = "https://planetarycomputer.microsoft.com/api/stac/v1/search"
N, RES = 3072, 10.0                                  # 30.72 km box at 10 m
COS = float(np.cos(np.radians(37.0)))                # gamma0 -> approx. sigma0 (D26)
CLOUDY = [0, 1, 3, 8, 9, 10]                         # SCL: nodata, saturated, cloud shadow, clouds, cirrus

# lon, lat, flood S1 date, flood S1 relative orbit, normal-date search window (same orbit), S2 reference date or None
EVENTS = {
    "porto_alegre_2024": dict(lon=-51.25, lat=-29.98, flood="2024-05-11", orbit=24, normal=("2025-05-01", "2025-05-20"),
                              s2="2024-05-08", place="Porto Alegre / Guaiba, Brazil", kind="river plain + city"),
    "pakistan_sindh_2022": dict(lon=67.70, lat=26.75, flood="2022-09-08", orbit=42, normal=("2023-09-10", "2023-09-20"),
                                s2="2022-09-08", place="Dadu / Johi, Sindh, Pakistan", kind="arid plain"),
    "valencia_2024": dict(lon=-0.40, lat=39.38, flood="2024-11-01", orbit=110, normal=("2023-10-25", "2023-11-15"),
                          s2="2024-10-31", place="Valencia / l'Horta Sud, Spain", kind="urban + farmland"),
    "kakhovka_2023": dict(lon=32.70, lat=46.62, flood="2023-06-13", orbit=65, normal=("2023-05-28", "2023-06-02"),
                          s2="2023-06-13", place="Kherson / lower Dnipro, Ukraine (dam breach)", kind="river delta + wetland"),
    "sylhet_2022": dict(lon=91.55, lat=24.95, flood="2022-06-18", orbit=77, normal=("2023-06-10", "2023-06-30"),
                        s2=None, place="Sylhet / Sunamganj, Bangladesh", kind="monsoon wetland (no clear optical)"),
}
# Second check (D41). Dates were fixed by data availability before any model was run: radar and optical at most 3 days
# apart, >= 30 % clear, water index >= 5 % of the clear area; of the pairs that pass, the one with the most clear water.
# Multan: the first choice (9 Sep) had radar and optical data on opposite halves of the box, so the next pair is used.
# Three candidates failed that rule and were dropped: Charente 2026, Indian Punjab 2025, Beledweyne 2023.
_NEW = [  # key, lon, lat, flood S1 date, orbit, normal-date window, S2 date, place, landscape
    ("evros_2026", 26.45, 41.20, "2026-02-24", 29, ("2025-02-10", "2025-03-15"), "2026-02-23",
     "Evros / Maritsa, Greece and Turkey", "river plain"),
    ("tejo_2026", -8.55, 39.30, "2026-02-02", 52, ("2025-01-15", "2025-02-28"), "2026-02-02",
     "Tejo / Santarem, Portugal", "river plain"),
    ("cordoba_2026", -75.85, 8.95, "2026-02-14", 142, ("2025-02-01", "2025-03-15"), "2026-02-14",
     "Lower Sinu, Cordoba, Colombia", "tropical wetland"),
    ("gharb_2026", -6.10, 34.60, "2026-02-14", 147, ("2025-02-01", "2025-03-15"), "2026-02-14",
     "Gharb plain / Sebou, Morocco", "farmland"),
    ("limpopo_2026", 33.55, -24.85, "2026-01-24", 6, ("2025-01-10", "2025-02-15"), "2026-01-24",
     "Lower Limpopo, Mozambique", "river plain"),
    ("multan_2025", 71.40, 30.10, "2025-09-14", 5, ("2024-09-01", "2024-09-30"), "2025-09-14",
     "Multan / Chenab, Pakistan", "irrigated farmland"),
    ("channel_country_2025", 143.80, -27.95, "2025-04-04", 89, ("2024-04-01", "2024-05-15"), "2025-04-07",
     "Channel Country, Queensland, Australia", "arid floodplain"),
    ("thessaly_2023", 22.05, 39.52, "2023-09-12", 175, ("2022-09-01", "2022-10-05"), "2023-09-10",
     "Thessaly (Storm Daniel), Greece", "farmland"),
    ("emilia_romagna_2023", 11.95, 44.48, "2023-05-23", 117, ("2022-05-10", "2022-06-15"), "2023-05-23",
     "Emilia-Romagna, Italy", "farmland + towns"),
    ("forbes_2022", 147.95, -33.40, "2022-11-19", 45, ("2023-11-05", "2023-12-10"), "2022-11-18",
     "Forbes / Lachlan River, Australia", "farmland"),
    ("lokoja_2022", 6.75, 7.80, "2022-10-25", 30, ("2023-02-01", "2023-03-15"), "2022-10-24",
     "Lokoja, Niger-Benue confluence, Nigeria", "tropical river valley"),
    ("bentiu_2021", 29.80, 9.25, "2021-11-04", 94, ("2019-04-01", "2019-05-15"), "2021-11-06",
     "Bentiu, South Sudan", "flooded grassland"),
]
FIRST, SECOND = "first check, 2022-2024", "second check, 2021-2026"
for _e in EVENTS.values():
    _e["set"] = FIRST
EVENTS |= {k: dict(lon=lon, lat=lat, flood=fl, orbit=o, normal=nm, s2=s2, place=pl, kind=kd, set=SECOND)
           for k, lon, lat, fl, o, nm, s2, pl, kd in _NEW}
# Final test of the second-generation models (D43): never used for training or any choice, scored by scripts/35_fusion.py.
# Same availability rule as _NEW; no normal-date radar is needed.
_FINAL = [
    ("rufiji_2024", 38.95, -7.95, "2024-05-13", 57, "2024-05-14", "Rufiji, Tanzania", "river delta"),
    ("oder_2024", 17.60, 50.75, "2024-09-20", 22, "2024-09-21", "Oder / Lewin Brzeski, Poland", "farmland + towns"),
    ("petropavl_2024", 69.10, 54.95, "2024-04-17", 27, "2024-04-16", "Petropavl / Ishim River, Kazakhstan", "steppe + city"),
    ("aller_2024", 9.35, 52.75, "2024-01-08", 139, "2024-01-09", "Aller / Lower Saxony, Germany", "farmland"),
    ("mopti_2024", -4.15, 14.60, "2024-10-15", 45, "2024-10-13", "Mopti / Inner Niger Delta, Mali", "semi-arid wetland"),
    ("maiduguri_2024", 13.25, 11.95, "2024-09-12", 88, "2024-09-12", "Maiduguri, Nigeria", "city + savanna"),
    ("bongor_2024", 15.30, 10.40, "2024-10-30", 80, "2024-10-29", "Bongor / Logone, Chad", "savanna floodplain"),
    ("taree_2025", 152.55, -31.88, "2025-05-26", 147, "2025-05-29", "Taree / Manning River, Australia", "coast + farmland"),
    ("huarong_2024", 112.80, 29.45, "2024-07-28", 113, "2024-07-30", "Huarong / Dongting Lake, China", "rice fields + lakes"),
    ("ingham_2025", 146.15, -18.65, "2025-02-03", 89, "2025-02-06", "Ingham, Queensland, Australia", "tropical farmland"),
    ("bago_2024", 96.55, 17.35, "2024-09-28", 143, "2024-09-28", "Bago, Myanmar", "rice fields"),
    ("ayutthaya_2022", 100.40, 14.45, "2022-10-11", 172, "2022-10-13", "Ayutthaya, Thailand", "rice fields + city"),
    ("fitzroy_2023", 125.40, -18.35, "2023-01-11", 119, "2023-01-10", "Fitzroy Crossing, Australia", "savanna"),
    ("bahia_blanca_2025", -62.10, -38.75, "2025-03-15", 141, "2025-03-18", "Bahia Blanca, Argentina", "coast + city"),
    ("tulare_2023", -119.75, 36.05, "2023-05-25", 137, "2023-05-26", "Tulare Lake, California, USA", "irrigated farmland"),
    ("trinidad_2025", -65.00, -14.85, "2025-04-16", 3, "2025-04-16", "Trinidad / Beni, Bolivia", "tropical savanna"),
    ("shire_2023", 35.25, -16.60, "2023-03-22", 79, "2023-03-21", "Lower Shire, Malawi (Cyclone Freddy)", "wetland + farmland"),
    ("ohio_2025", -88.05, 37.80, "2025-04-16", 92, "2025-04-16", "Ohio / Wabash River, USA", "farmland"),
    ("kosi_2024", 86.60, 25.90, "2024-10-09", 121, "2024-10-08", "Kosi, Bihar, India", "farmland"),
    ("mekong_2022", 105.20, 11.30, "2022-10-12", 18, "2022-10-12", "Mekong, Cambodia", "rice fields + wetland"),
]
THIRD = "final test, 2022-2025"
DROPPED = {"aller_2024": "snow on 32 % of the box", "maiduguri_2024": "radar covers 1 % of the box"}  # before scoring (D43)
EVENTS |= {k: dict(lon=lon, lat=lat, flood=fl, orbit=o, normal=None, s2=s2, place=pl, kind=kd, set=THIRD)
           for k, lon, lat, fl, o, s2, pl, kd in _FINAL}


_getaddrinfo = socket.getaddrinfo


def _ipv4_only(host, port, family=0, *a, **k):
    """Some networks advertise an IPv6 route to the service that does not answer: every call then times out."""
    return _getaddrinfo(host, port, socket.AF_INET, *a, **k)


socket.getaddrinfo = _ipv4_only


def _retry(fn, tries: int = 5):
    """Network calls with retries (transient DNS / HTTP / GDAL read errors)."""
    import time

    for i in range(tries):
        try:
            return fn()
        except Exception:  # noqa: BLE001
            if i == tries - 1:
                raise
            time.sleep(5 * (i + 1))


def _post(body: dict) -> list[dict]:
    req = urllib.request.Request(STAC, data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    return _retry(lambda: json.load(urllib.request.urlopen(req, timeout=120)))["features"]


def _token(coll: str) -> str:
    url = f"https://planetarycomputer.microsoft.com/api/sas/v1/token/{coll}"
    return _retry(lambda: json.load(urllib.request.urlopen(url, timeout=60)))["token"]


def _grid(ev: dict) -> tuple[str, rasterio.Affine, list[float]]:
    from rasterio.warp import transform as wtrans

    zone = int((ev["lon"] + 180) // 6) + 1
    crs = f"EPSG:{(32700 if ev['lat'] < 0 else 32600) + zone}"
    (x,), (y,) = wtrans("EPSG:4326", crs, [ev["lon"]], [ev["lat"]])
    x0, y1 = round(x / 10) * 10 - N * RES / 2, round(y / 10) * 10 + N * RES / 2
    bbox = [ev["lon"] - 0.2, ev["lat"] - 0.2, ev["lon"] + 0.2, ev["lat"] + 0.2]
    return crs, rasterio.transform.from_origin(x0, y1, RES, RES), bbox


def _read(href: str, crs: str, tr, nearest: bool = False) -> np.ndarray:
    return _retry(lambda: _read_once(href, crs, tr, nearest))


def _read_once(href: str, crs: str, tr, nearest: bool = False) -> np.ndarray:
    """Warp one asset onto the box grid (handles other UTM zones / tiles); 0 = outside."""
    from rasterio.enums import Resampling
    from rasterio.vrt import WarpedVRT

    with rasterio.open(href) as src, WarpedVRT(src, crs=crs, transform=tr, width=N, height=N, nodata=0,
                                               resampling=Resampling.nearest if nearest else Resampling.bilinear) as v:
        return v.read(1).astype(np.float32)


def _day(d: str) -> str:
    return f"{d}T00:00:00Z/{d}T23:59:59Z"


def _s1(items: list[dict], crs: str, tr, tk: str) -> np.ndarray:
    out = np.full((2, N, N), np.nan, np.float32)
    for f in items:  # several slices of the same pass may be needed to cover the box
        for i, b in enumerate(("vv", "vh")):
            a = _read(f["assets"][b]["href"] + "?" + tk, crs, tr)
            m = np.isnan(out[i]) & (a > 0)
            out[i][m] = 10 * np.log10(a[m] * COS)
    return out


def fetch(names: list[str]) -> None:
    tk1, tk2 = _token("sentinel-1-rtc"), _token("sentinel-2-l2a")
    for name in names:
        ev = EVENTS[name]
        crs, tr, bb = _grid(ev)
        d = ROOT / "data" / "external" / name
        d.mkdir(parents=True, exist_ok=True)
        prof = dict(driver="GTiff", height=N, width=N, crs=crs, transform=tr, compress="deflate", tiled=True)
        fl = [f for f in _post({"collections": ["sentinel-1-rtc"], "bbox": bb, "datetime": _day(ev["flood"]), "limit": 20})
              if f["properties"].get("sat:relative_orbit") == ev["orbit"]]
        a, b = ev["normal"] or (ev["flood"], ev["flood"])
        nm = [f for f in _post({"collections": ["sentinel-1-rtc"], "bbox": bb, "limit": 50,
                                "datetime": f"{a}T00:00:00Z/{b}T23:59:59Z"})
              if f["properties"].get("sat:relative_orbit") == ev["orbit"]]
        if not fl or not nm:
            raise SystemExit(f"{name}: {len(fl)} flood and {len(nm)} normal radar scenes found, both are needed")
        nd = sorted({f["properties"]["datetime"][:10] for f in nm})[0]
        nm = [f for f in nm if f["properties"]["datetime"][:10] == nd]
        for tag, items, date in (("flood", fl, ev["flood"]), ("normal", nm, nd))[:2 if ev["normal"] else 1]:
            arr = _s1(items, crs, tr, tk1)
            with rasterio.open(d / f"s1_{tag}.tif", "w", count=2, dtype="float32", **prof) as dst:
                dst.write(arr)
                dst.update_tags(DATE=date, SOURCE=";".join(f["id"] for f in items) + " (PC sentinel-1-rtc; dB, x cos37)",
                                LICENSE="contains modified Copernicus Sentinel data")
            print(f"{name} {tag} {date}: {len(items)} item(s), valid {100 * np.isfinite(arr).all(0).mean():.1f}%, "
                  f"VV median {np.nanmedian(arr[0]):.2f} dB", flush=True)
        if ev["s2"]:
            keys = ("B02", "B03", "B04", "B11", "SCL")
            ref = {k: np.full((N, N), np.nan, np.float32) for k in keys}
            fs = _post({"collections": ["sentinel-2-l2a"], "bbox": bb, "datetime": _day(ev["s2"]), "limit": 20})
            for f in sorted(fs, key=lambda f: f["properties"]["eo:cloud_cover"]):
                scl = _read(f["assets"]["SCL"]["href"] + "?" + tk2, crs, tr, nearest=True)
                take = np.isnan(ref["SCL"]) & (scl > 0)
                if not take.any():
                    continue
                for k in keys:
                    v = scl if k == "SCL" else _read(f["assets"][k]["href"] + "?" + tk2, crs, tr)
                    ref[k][take] = v[take]
            with rasterio.open(d / "s2_ref.tif", "w", count=5, dtype="float32", **prof) as dst:
                dst.write(np.stack([ref[k] for k in keys]))
                dst.update_tags(DATE=ev["s2"], BANDS=",".join(keys), LICENSE="contains modified Copernicus Sentinel data")
            clear = np.isfinite(ref["SCL"]) & ~np.isin(ref["SCL"], CLOUDY)
            both = clear & np.isfinite(rasterio.open(d / "s1_flood.tif").read()).all(0)
            print(f"{name} S2 {ev['s2']}: {len(fs)} item(s), clear {100 * clear.mean():.1f}%, with radar "
                  f"{100 * both.mean():.1f}%, snow {100 * (ref['SCL'] == 11).mean():.1f}%", flush=True)


def run_map(names: list[str]) -> None:
    from floodmap import FloodMapper
    from tiling import map_scene

    fm = FloodMapper(threads=6)
    for name in names:
        r = ROOT / "results" / "external" / name
        r.mkdir(parents=True, exist_ok=True)
        for tag in ("flood", "normal"):
            s = map_scene(fm, ROOT / "data" / "external" / name / f"s1_{tag}.tif", r / f"s1_{tag}_flood.tif",
                          mc_samples=20, progress=False)
            print(f"{name} {tag}: water {s.water_km2:.1f} km2 of {s.valid_km2:.1f} km2, {s.tiles} tiles, {s.seconds:.0f}s")


TEACHER_BANDS = ("B02", "B03", "B04", "B8A", "B11", "B12")  # = S2Hand indices 1, 2, 3, 8, 11, 12 (scripts/_teacher.py)


def s2bands(names: list[str]) -> None:
    """Teacher input: the 6 Prithvi bands from the same L2A scenes as the reference. L2A digital numbers from processing
    baseline >= 04.00 carry a +1000 offset, removed here. Note: the teacher was trained on L1C (top of atmosphere)."""
    tk = _token("sentinel-2-l2a")
    for name in names:
        ev = EVENTS[name]
        if not ev["s2"]:
            continue
        crs, tr, bb = _grid(ev)
        out = np.full((len(TEACHER_BANDS), N, N), np.nan, np.float32)
        scl_done = np.zeros((N, N), bool)
        fs = _post({"collections": ["sentinel-2-l2a"], "bbox": bb, "datetime": _day(ev["s2"]), "limit": 20})
        for f in sorted(fs, key=lambda f: f["properties"]["eo:cloud_cover"]):
            scl = _read(f["assets"]["SCL"]["href"] + "?" + tk, crs, tr, nearest=True)
            take = ~scl_done & (scl > 0)
            if not take.any():
                continue
            off = 1000.0 if str(f["properties"].get("s2:processing_baseline", "00")) >= "04.00" else 0.0
            for i, k in enumerate(TEACHER_BANDS):
                a = _read(f["assets"][k]["href"] + "?" + tk, crs, tr)
                out[i][take] = np.clip(a[take] - off, 0, None)
            scl_done |= take
        with rasterio.open(ROOT / "data" / "external" / name / "s2_teacher.tif", "w", driver="GTiff", height=N, width=N,
                           count=len(TEACHER_BANDS), dtype="float32", crs=crs, transform=tr, compress="deflate",
                           tiled=True) as dst:
            dst.write(out)
            dst.update_tags(DATE=ev["s2"], BANDS=",".join(TEACHER_BANDS), NOTE="L2A DN, BOA offset removed")
        print(f"{name}: teacher bands written, coverage {100 * np.isfinite(out[0]).mean():.1f}%", flush=True)


def teacher(names: list[str]) -> None:
    """Env B only: run Prithvi on 512x512 tiles (3072 = 6 x 512, no overlap needed for a ViT on 512 inputs)."""
    import torch

    sys.path.insert(0, str(ROOT / "scripts"))
    from _teacher import load_teacher, teacher_prob

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, mean, std, _ = load_teacher(dev)
    for name in names:
        f = ROOT / "data" / "external" / name / "s2_teacher.tif"
        if not f.exists():
            continue
        with rasterio.open(f) as src:
            a, prof = src.read(), src.profile
        x = np.nan_to_num(a) * 1e-4
        x = (x - mean[:, None, None]) / std[:, None, None]
        tiles = [(y, xx) for y in range(0, N, 512) for xx in range(0, N, 512)]
        prob = np.zeros((N, N), np.float32)
        for i in range(0, len(tiles), 4):
            batch = tiles[i:i + 4]
            p = teacher_prob(model, np.stack([x[:, y:y + 512, xx:xx + 512] for y, xx in batch]).astype(np.float32), dev)
            for (y, xx), pp in zip(batch, p):
                prob[y:y + 512, xx:xx + 512] = pp
        prob[~np.isfinite(a).all(0)] = np.nan
        prof.update(count=1, dtype="float32")
        with rasterio.open(ROOT / "results" / "external" / name / "teacher_prob.tif", "w", **prof) as dst:
            dst.write(prob[None])
        print(f"{name}: teacher water {100 * np.nanmean(prob >= 0.5):.1f}% of covered pixels", flush=True)


def photo_sample(name: str) -> None:
    """512x512 radar chip + 7-band Sentinel-2 chip of a final-test flood: the window nearest to 40 % water, 85 % clear."""
    d, prof = ROOT / "data" / "external" / name, dict(driver="GTiff", height=512, width=512, compress="deflate", predictor=2)
    _, b3, _, b11, scl = rasterio.open(d / "s2_ref.tif").read()
    vv = rasterio.open(d / "s1_flood.tif").read(1)
    clear = np.isfinite(scl) & ~np.isin(scl, CLOUDY)
    water = clear & ((b3 - b11) / (b3 + b11 + 1e-6) > 0)
    best, by, bx = 9.0, 0, 0
    for y in range(0, N - 511, 128):
        for x in range(0, N - 511, 128):
            s = np.s_[y:y + 512, x:x + 512]
            v = abs(water[s].sum() / max(clear[s].sum(), 1) - 0.4) + abs(clear[s].mean() - 0.85) + 9 * (~np.isfinite(vv[s])).any()
            if v < best:
                best, by, bx = v, y, x
    w = rasterio.windows.Window(bx, by, 512, 512)
    with rasterio.open(d / "s1_flood.tif") as a, rasterio.open(d / "s2_teacher.tif") as b:
        prof |= dict(crs=a.crs, transform=a.window_transform(w))
        look = np.concatenate([np.nan_to_num(b.read(window=w)).clip(0, 65535), np.nan_to_num(scl[by:by + 512, bx:bx + 512])[None]])
        for tag, arr, kind in (("flood", a.read(window=w), "float32"), ("optical", np.round(look).astype(np.uint16), "uint16")):
            with rasterio.open(ROOT / "app" / "samples" / f"new_{name}_{tag}.tif", "w", count=len(arr), dtype=kind,
                               **(prof | {"predictor": 1 if kind == "float32" else 2})) as dst:
                dst.write(arr)
                dst.update_tags(EVENT=EVENTS[name]["place"], LICENSE="contains modified Copernicus Sentinel data")
    s = np.s_[by:by + 512, bx:bx + 512]
    print(f"{name}: sample window y={by} x={bx}, clear {clear[s].mean():.2f}, water of clear {water[s].sum() / clear[s].sum():.2f}")


def samples(names: list[str]) -> None:
    """512x512 flood / normal chip pairs for the app's sample gallery: the window with the most new flooding."""
    out = ROOT / "app" / "samples"
    for name in names:
        if EVENTS[name]["set"] == THIRD:
            photo_sample(name)
            continue
        r, d = ROOT / "results" / "external" / name, ROOT / "data" / "external" / name
        fo, no = (rasterio.open(r / f"s1_{t}_flood.tif").read(1) for t in ("flood", "normal"))
        new = ((fo == 1) & (no == 0)).astype(np.float32)
        best, by, bx = -1.0, 0, 0
        for y in range(0, N - 511, 128):
            for x in range(0, N - 511, 128):
                v = new[y:y + 512, x:x + 512].mean() - 0.5 * (no[y:y + 512, x:x + 512] == 1).mean()  # avoid open sea
                if v > best:
                    best, by, bx = v, y, x
        for tag in ("flood", "normal"):
            with rasterio.open(d / f"s1_{tag}.tif") as src:
                w = rasterio.windows.Window(bx, by, 512, 512)
                a, tr, crs, date = src.read(window=w), src.window_transform(w), src.crs, src.tags().get("DATE")
            with rasterio.open(out / f"new_{name}_{tag}.tif", "w", driver="GTiff", height=512, width=512, count=2,
                               dtype="float32", crs=crs, transform=tr, compress="deflate") as dst:
                dst.write(a)
                dst.update_tags(DATE=date, EVENT=EVENTS[name]["place"], LICENSE="contains modified Copernicus Sentinel data")
        print(f"{name}: sample window y={by} x={bx}, new-flood fraction {new[by:by + 512, bx:bx + 512].mean():.2f}")


def _scores(pred: np.ndarray, ref: np.ndarray, m: np.ndarray) -> dict:
    tp, fp, fn = int((pred & ref & m).sum()), int((pred & ~ref & m).sum()), int((~pred & ref & m).sum())
    return {"iou": tp / max(tp + fp + fn, 1), "precision": tp / max(tp + fp, 1), "recall": tp / max(tp + fn, 1)}


def compare(names: list[str]) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import ListedColormap

    rows = []
    for name in names:
        ev = EVENTS[name]
        d, r = ROOT / "data" / "external" / name, ROOT / "results" / "external" / name
        fo, no = (rasterio.open(r / f"s1_{t}_flood.tif").read() for t in ("flood", "normal"))
        with rasterio.open(d / "s1_flood.tif") as src:
            vv, fdate = src.read(1), src.tags().get("DATE")
        with rasterio.open(d / "s1_normal.tif") as src:
            ndate = src.tags().get("DATE")
        wf, valid = fo[0] == 1, fo[0] != 255
        new = wf & (no[0] == 0)
        row = {"event": name, "set": ev["set"], "place": ev["place"], "landscape": ev["kind"], "flood_s1": fdate, "normal_s1": ndate,
               "optical_ref": ev["s2"] or "none (cloud)", "water_km2_flood": wf.sum() * 1e-4,
               "water_km2_normal": (no[0] == 1).sum() * 1e-4, "new_flood_km2": new.sum() * 1e-4,
               "mean_uncertainty": float(fo[2][valid].mean() / 100)}
        panels = []
        if ev["s2"]:
            b2, b3, b4, b11, scl = rasterio.open(d / "s2_ref.tif").read()
            clear = np.isfinite(scl) & ~np.isin(scl, CLOUDY) & np.isfinite(b3) & np.isfinite(b11)
            ref = ((b3 - b11) / (b3 + b11 + 1e-6) > 0) & clear
            m = clear & valid
            row["clear_pct"] = 100 * m.mean()
            if m.mean() > 0.05:
                for k, v in _scores(wf, ref, m).items():
                    row[f"student_{k}"] = v
                for k, v in _scores(vv < -18, ref, m).items():
                    row[f"vv_threshold_{k}"] = v
                row["optical_water_pct"] = 100 * ref[m].mean()
                # stricter: drop pixels that are water on the normal date too (sea, rivers, lakes), which are easy
                m2 = m & (no[0] == 0)
                for k, v in _scores(wf, ref, m2).items():
                    row[f"student_{k}_excl_normal_water"] = v
                row["vv_threshold_iou_excl_normal_water"] = _scores(vv < -18, ref, m2)["iou"]
                tf = r / "teacher_prob.tif"
                if tf.exists():  # NB the reference is computed from the very image the teacher sees: biased to it
                    tw = rasterio.open(tf).read(1) >= 0.5
                    for k, v in _scores(tw, ref, m).items():
                        row[f"teacher_{k}"] = v
                    row["teacher_iou_excl_normal_water"] = _scores(tw, ref, m2)["iou"]
                    row["student_teacher_iou_clear"] = _scores(wf, tw, m)["iou"]
            rgb = np.clip(np.nan_to_num(np.stack([b4, b3, b2], -1)) / 2500, 0, 1)
            agree = np.full(wf.shape, 4, np.uint8)
            agree[m] = 0
            agree[m & wf & ref], agree[m & wf & ~ref], agree[m & ~wf & ref] = 1, 2, 3
            panels += [(rgb, None, f"Sentinel-2 true colour, {ev['s2']}"),
                       (agree, ListedColormap(["#f2f2f2", "#1f77b4", "#d62728", "#ff9f1c", "#bbbbbb"]),
                        "vs optical: blue agree, red radar-only, orange optical-only, grey cloud")]
        newm = np.zeros(wf.shape, np.uint8)
        newm[no[0] == 1], newm[new] = 1, 2
        panels = [(np.clip((vv + 25) / 25, 0, 1), "gray", f"Sentinel-1 VV, {fdate} (input)")] + panels + [
            (fo[1] / 100, "viridis", "Student water probability"), (fo[2] / 100, "magma", "MC-dropout uncertainty"),
            (newm, ListedColormap(["#f2f2f2", "#7aa6d9", "#d62728"]), f"Red: water {fdate} but not {ndate}")]
        s = slice(None, None, 3)
        fig, ax = plt.subplots(1, len(panels), figsize=(4.6 * len(panels), 5.4))
        for a, (img, cm, t) in zip(ax, panels):
            cont = cm in ("gray", "viridis", "magma")
            a.imshow(img[s, s], cmap=cm, vmin=0 if cont else None, vmax=1 if cont else None, interpolation="nearest")
            a.set_title(t, fontsize=9)
            a.axis("off")
        sc = (f"IoU {row['student_iou']:.3f} vs optical (VV<-18 dB: {row['vv_threshold_iou']:.3f}), "
              if "student_iou" in row else "no clear optical image: no score, ")
        fig.suptitle(f"{ev['place']} ({ev['kind']}), 30.7 km box. Student (radar only, INT8): {sc}"
                     f"water {row['water_km2_flood']:.0f} km2 vs {row['water_km2_normal']:.0f} km2 normal.\n"
                     "Research prototype. Not for operational flood decisions. Contains modified Copernicus Sentinel "
                     "data, via Microsoft Planetary Computer.", fontsize=10)
        fig.tight_layout(rect=(0, 0, 1, 0.88))
        fig.savefig(ROOT / "results" / "figures" / f"external_{name}.png", dpi=100)
        plt.close(fig)
        rows.append(row)
        print({k: (round(v, 3) if isinstance(v, float) else v) for k, v in row.items()}, flush=True)
    out = ROOT / "results" / "tables" / "t9_external.csv"
    old = pd.read_csv(out) if out.exists() else pd.DataFrame()
    new = pd.DataFrame(rows)
    if len(old):
        old = old[~old.event.isin(new.event)]
    tab = pd.concat([old, new], ignore_index=True)
    tab.to_csv(out, index=False)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("step", choices=["fetch", "map", "s2bands", "teacher", "compare", "samples", "all"],
                    help="'teacher' needs Env B (.venv-teacher); 'all' = fetch, map, compare")
    ap.add_argument("--events", nargs="+", choices=list(EVENTS),
                    default=[e for e, ev in EVENTS.items() if ev["set"] != THIRD], help="default: all except the final test")
    args = ap.parse_args()
    for step in (["fetch", "map", "compare"] if args.step == "all" else [args.step]):
        {"fetch": fetch, "map": run_map, "s2bands": s2bands, "teacher": teacher, "compare": compare,
         "samples": samples}[step](args.events)
