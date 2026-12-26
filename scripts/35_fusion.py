"""Radar + optical fusion: selection by cross-validation, expert-label check and the final test (docs/DEVIATIONS.md D43).

    python scripts/35_fusion.py cv                                  # 4-fold selection on the 16 floods of D27 / D41
    python scripts/35_fusion.py bench --radar RUN --optical RUN     # Sen1Floods11 valid / test / Bolivia, expert labels
    python scripts/35_fusion.py final --radar RUN --optical RUN     # floods never used for training or any choice
    python scripts/35_fusion.py lookalikes --radar RUN --optical RUN   # the five no-flood sites of 27_stress_test.py

Fusion, per pixel: p = w * p_optical + (1 - w) * p_radar where the image is clear, p = p_radar elsewhere.
`cv` scores every flood with models that never saw it (runs <RECIPE>_CV<k>_seed0). The rule kept from `cv` is stored in
results/fusion_rule.json and only read by the other two steps. `final` needs the boxes of the third set in
scripts/24_external_case_study.py (steps fetch, s2bands, teacher).
Note on the flood reference: it is a water index of the very image the optical models see, so it favours them; the
better evidence for fusion is `bench`, where experts drew the labels by hand (also on optical images).
"""
from __future__ import annotations

import argparse
import importlib.util
import sys

import _common  # noqa: F401
import numpy as np
import pandas as pd
import rasterio
import torch

from floodkd.io import load_splits
from floodkd.train_loop import load_trained
from floodkd.transforms import build_channels, build_optical
from floodkd.utils import ROOT, load_json, save_json

TAB, RULE = ROOT / "results" / "tables", ROOT / "results" / "fusion_rule.json"
RADAR = ("FLOODS", "FLOODS_NEGJRC")
WEIGHTS, THRESHOLDS = (0.0, 0.3, 0.5, 0.7, 1.0), (0.3, 0.4, 0.5)
DEV = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def _mod(name: str, file: str):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / file)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


ext = _mod("ext", "24_external_case_study.py")
S1_STATS = load_json(ROOT / "data" / "stats.json")


@torch.no_grad()
def predict(run: str, arr: np.ndarray, optical: bool = False) -> np.ndarray:
    """Water probability of a (bands, H, W) array, 512x512 tiles without overlap; 0 where the input is missing."""
    if run not in _CACHE:
        _CACHE[run] = load_trained(ROOT / "runs" / run, str(DEV))[0].eval()
    model, out = _CACHE[run], np.zeros(arr.shape[1:], np.float32)
    stats = load_json(ROOT / "data" / "stats_s2.json") if optical else S1_STATS
    for y in range(0, arr.shape[1], 512):
        for x in range(0, arr.shape[2], 512):
            t = arr[:, y:y + 512, x:x + 512].astype(np.float32)
            xx, fin = build_optical(t, stats) if optical else build_channels(t, stats, True)
            if fin.any():
                z = model(torch.from_numpy(xx)[None].to(DEV)).float()
                out[y:y + 512, x:x + 512] = torch.sigmoid(z).cpu().numpy()[0, 0] * fin
    return out


_CACHE: dict = {}


def fuse(pr: np.ndarray, po: np.ndarray, clear: np.ndarray, w: float) -> np.ndarray:
    return np.where(clear, w * po + (1 - w) * pr, pr)


def load_box(name: str) -> dict:
    d = ROOT / "data" / "external" / name
    s1 = rasterio.open(d / "s1_flood.tif").read()
    _, b3, _, b11, scl = rasterio.open(d / "s2_ref.tif").read()
    s2 = rasterio.open(d / "s2_teacher.tif").read() * 1e-4
    clear = np.isfinite(scl) & ~np.isin(scl, ext.CLOUDY) & np.isfinite(b3) & np.isfinite(b11)
    ref = ((b3 - b11) / (b3 + b11 + 1e-6) > 0) & clear
    vv, valid = s1[0], np.isfinite(s1).all(0)
    t = rasterio.open(ROOT / "results" / "external" / name / "teacher_prob.tif").read(1)
    return {"s1": s1, "s2": s2, "clear": clear, "ref": ref, "m": clear & valid, "vv": vv, "teacher": np.nan_to_num(t)}


def scores(pred: np.ndarray, ref: np.ndarray, m: np.ndarray) -> dict:
    s = ext._scores(pred, ref, m)
    return s | {"accuracy": float((pred == ref)[m].mean()), "f1": 2 * s["iou"] / (1 + s["iou"])}


# --------------------------------------------------------------------------- selection
def cv() -> None:
    folds = pd.read_csv(ROOT / "data" / "splits" / "flood_chips.csv").groupby("event", sort=False).fold.first()
    rows = []
    for name, k in folds.items():
        b = load_box(name)
        po = predict(f"OPTICAL_CV{k}_seed0", b["s2"], optical=True)
        base = predict("FULL_seed0", b["s1"])  # never saw any of these floods
        for rec, pr in [("FULL", base)] + [(r, predict(f"{r}_CV{k}_seed0", b["s1"])) for r in RADAR]:
            for w in WEIGHTS:
                p = fuse(pr, po, b["clear"], w)
                for t in THRESHOLDS:
                    s = scores(p >= t, b["ref"], b["m"])
                    rows.append({"event": name, "radar": rec, "w": w, "threshold": t, "iou": s["iou"], "accuracy": s["accuracy"]})
        print(name, "done", flush=True)
    d = pd.DataFrame(rows)
    d.round(4).to_csv(TAB / "t18_fusion_cv.csv", index=False)
    g = d.groupby(["radar", "w", "threshold"])[["iou", "accuracy"]].mean().unstack("threshold").round(3)
    print(g.to_string())
    st, false = _mod("st", "27_stress_test.py"), []
    for s in st.SITES:
        f = st.DATA / s / "s1.tif"
        if f.exists():
            a, occ = rasterio.open(f).read(), rasterio.open(st.DATA / s / "occurrence.tif").read(1)
            land = np.isfinite(a).all(0) & (occ < 5)
            for r in ["FULL_seed0"] + [f"{r}_CV{k}_seed0" for r in RADAR for k in range(4)]:
                false.append({"site": s, "run": r.split("_CV")[0], "false_pct": 100 * float((predict(r, a) >= 0.5)[land].mean())})
    print(pd.DataFrame(false).pivot_table(index="site", columns="run", values="false_pct").round(1).to_string())
    for r in ["FULL_seed0"] + [f"{r}_CV{k}_seed0" for r in RADAR for k in range(4)]:
        print(r, "Sen1Floods11 validation", round(load_json(ROOT / "runs" / r / "train_summary.json")["best_val_water_iou"], 4))


# --------------------------------------------------------------------------- expert labels
def bench(radar: str, optical: str) -> None:
    rule, rows = load_json(RULE), []
    for split in ("valid", "test", "bolivia"):
        acc = {k: np.zeros(4) for k in ("radar", "optical", "radar + optical")}
        for c in load_splits(ROOT / "data" / "splits")[split]:
            z = np.load(ROOT / "data" / "processed" / split / f"{c}.npz")
            s1, y = z["s1"].astype(np.float32), z["label"]
            s2 = np.load(ROOT / "data" / "processed_s2" / split / f"{c}.npz")["s1"].astype(np.float32)
            m, has = (y != -1) & np.isfinite(s1).all(0), np.isfinite(s2).all(0)
            pr, po = predict(radar, s1), predict(optical, s2, optical=True)
            for k, p, t in (("radar", pr, rule["threshold_radar"]), ("optical", po, 0.5),
                            ("radar + optical", fuse(pr, po, has, rule["w"]), rule["threshold_fused"])):
                w = p >= t
                acc[k] += [(w & (y == 1) & m).sum(), (w & (y != 1) & m).sum(), (~w & (y == 1) & m).sum(), m.sum()]
        for k, (tp, fp, fn, n) in acc.items():
            rows.append({"split": split, "input": k, "iou": tp / (tp + fp + fn), "f1": 2 * tp / (2 * tp + fp + fn),
                         "precision": tp / (tp + fp), "recall": tp / (tp + fn), "accuracy": 1 - (fp + fn) / n,
                         "radar_run": radar, "optical_run": optical})
    d = pd.DataFrame(rows).round(4)
    f = TAB / "t19_fusion_bench.csv"
    if f.exists():
        old = pd.read_csv(f)
        d = pd.concat([old[~((old.radar_run == radar) & (old.optical_run == optical))], d], ignore_index=True)
    d.to_csv(f, index=False)
    print(d[d.radar_run == radar].to_string(index=False))


# --------------------------------------------------------------------------- final test
def app_predict(name: str) -> np.ndarray:
    """The same scene through the packaged app (compressed models, app/floodmap.py), radar and photo files as a user has them."""
    sys.path.insert(0, str(ROOT / "app"))
    from floodmap import FloodMapper

    d, fm = ROOT / "data" / "external" / name, _CACHE.setdefault("app", FloodMapper())
    s1, s2 = rasterio.open(d / "s1_flood.tif").read(), rasterio.open(d / "s2_teacher.tif").read()
    look, out = np.concatenate([s2, rasterio.open(d / "s2_ref.tif").read(5)[None]]), np.zeros(s1.shape[1:], np.float32)
    for y in range(0, s1.shape[1], 512):
        for x in range(0, s1.shape[2], 512):
            t = np.s_[:, y:y + 512, x:x + 512]
            if np.isfinite(s1[t]).all(0).any():
                out[t[1:]] = np.nan_to_num(fm.predict(s1[t], None, 0, optical=look[t]).prob)
    return out


def final(radar: str, optical: str) -> None:
    rule, rows = load_json(RULE), []
    for name, ev in ext.EVENTS.items():
        if ev["set"] != ext.THIRD or name in ext.DROPPED:
            continue
        b = load_box(name)
        pr, po = predict(radar, b["s1"]), predict(optical, b["s2"], optical=True)
        old, app = predict("FULL_WEAK4K_S8_seed0", b["s1"]), app_predict(name)
        row = {"event": name, "place": ev["place"], "landscape": ev["kind"], "flood_s1": ev["flood"], "optical_ref": ev["s2"],
               "clear_pct": 100 * b["m"].mean(), "water_pct": 100 * b["ref"][b["m"]].mean(),
               "radar_run": radar, "optical_run": optical}
        for k, w in (("fused", fuse(pr, po, b["clear"], rule["w"]) >= rule["threshold_fused"]),
                     ("radar", pr >= rule["threshold_radar"]), ("optical", po >= 0.5), ("app", app >= 0.5), ("old_app", old >= 0.5),
                     ("teacher", b["teacher"] >= 0.5), ("vv_threshold", b["vv"] < -18)):
            row |= {f"{k}_{q}": v for q, v in scores(w, b["ref"], b["m"]).items()}
        rows.append(row)
    d = pd.DataFrame(rows)
    f = TAB / "t20_final_floods.csv"
    if f.exists():
        old_t = pd.read_csv(f)
        d = pd.concat([old_t[~((old_t.radar_run == radar) & (old_t.optical_run == optical))], d.round(4)], ignore_index=True)
    d.round(4).to_csv(f, index=False)
    d = d[(d.radar_run == radar) & (d.optical_run == optical)].set_index("event")
    for q in ("iou", "accuracy"):
        t = d[[c for c in d if c.endswith("_" + q)]].astype(float)
        t.loc["MEAN"] = t.mean()
        print(t.round(3).to_string(), "\n")


# --------------------------------------------------------------------------- no-flood sites
def _site_photo(site: str, st) -> tuple[np.ndarray, str]:
    """7 bands (6 reflectance DN + SCL) of the least cloudy Sentinel-2 day within 30 days of the radar image."""
    f = st.DATA / site / "s2.tif"
    if not f.exists():
        with rasterio.open(st.DATA / site / "s1.tif") as a:
            day, crs, tr = pd.Timestamp(a.tags()["DATE"]), a.crs, a.transform
        bb, tk = ext._grid(st.SITES[site])[2], ext._token("sentinel-2-l2a")
        span = "/".join(ext._day(str((day + pd.Timedelta(days=k)).date())).split("/")[i] for k, i in ((-30, 0), (30, 1)))
        it = ext._post({"collections": ["sentinel-2-l2a"], "bbox": bb, "datetime": span, "limit": 250})
        days = pd.DataFrame([{"d": x["properties"]["datetime"][:10], "c": x["properties"]["eo:cloud_cover"]} for x in it])
        g = days.groupby("d").c.agg(["mean", "size"])
        best = g[g["size"] >= g["size"].max()].sort_values("mean").index[0]
        out = np.full((7, *ext._read(it[0]["assets"]["SCL"]["href"] + "?" + tk, crs, tr, nearest=True).shape), np.nan, np.float32)
        for x in (x for x in it if x["properties"]["datetime"][:10] == best):
            off = 1000.0 if str(x["properties"].get("s2:processing_baseline", "00")) >= "04.00" else 0.0
            scl = ext._read(x["assets"]["SCL"]["href"] + "?" + tk, crs, tr, nearest=True)
            take = np.isnan(out[6]) & (scl > 0)
            for i, k in enumerate(ext.TEACHER_BANDS if take.any() else ()):
                out[i][take] = np.clip(ext._read(x["assets"][k]["href"] + "?" + tk, crs, tr)[take] - off, 0, None)
            out[6][take] = scl[take]
        with rasterio.open(f, "w", driver="GTiff", height=out.shape[1], width=out.shape[2], count=7, dtype="float32", crs=crs,
                           transform=tr, compress="deflate") as dst:
            dst.write(out)
            dst.update_tags(DATE=best, LICENSE="contains modified Copernicus Sentinel data")
    with rasterio.open(f) as src:
        return src.read(), src.tags()["DATE"]


def lookalikes(radar: str, optical: str) -> None:
    from concurrent.futures import ThreadPoolExecutor

    st, rows = _mod("st", "27_stress_test.py"), []
    with ThreadPoolExecutor(5) as pool:
        photos = dict(zip(st.SITES, pool.map(lambda s: _site_photo(s, st), st.SITES)))
    for s, (a, date) in photos.items():
        s1 = rasterio.open(st.DATA / s / "s1.tif").read()
        clear = np.isfinite(a).all(0) & ~np.isin(a[6], ext.CLOUDY)
        m = np.isfinite(s1).all(0) & (rasterio.open(st.DATA / s / "occurrence.tif").read(1) < 5) & clear
        pr, po = predict(radar, s1) >= 0.5, predict(optical, a[:6] * 1e-4, optical=True) >= 0.5
        snow = m & (a[6] == 11)
        rows.append({"site": s, "photo_date": date, "clear_pct": 100 * clear.mean(), "snow_pct_of_clear": 100 * snow.sum() / m.sum(),
                     "radar_false_pct": 100 * pr[m].mean(), "photo_false_pct": 100 * po[m].mean(),
                     "app_false_pct": 100 * np.where(a[6] == 11, pr, po)[m].mean(),   # the app uses radar on snow (D47)
                     "photo_false_pct_on_snow": 100 * po[snow].mean() if snow.any() else np.nan,
                     "radar_run": radar, "optical_run": optical})
    d = pd.DataFrame(rows).round(2)
    d.to_csv(TAB / "t21_photo_lookalikes.csv", index=False)
    print(d.drop(columns=["radar_run", "optical_run"]).to_string(index=False))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("step", choices=["cv", "bench", "final", "rule", "lookalikes"])
    ap.add_argument("--radar", default=None)
    ap.add_argument("--optical", default=None)
    ap.add_argument("--values", nargs=3, type=float, metavar=("W", "T_FUSED", "T_RADAR"), help="with step 'rule'")
    a = ap.parse_args()
    if a.step == "cv":
        cv()
    elif a.step == "rule":
        save_json({"w": a.values[0], "threshold_fused": a.values[1], "threshold_radar": a.values[2]}, RULE)
    else:
        {"bench": bench, "final": final, "lookalikes": lookalikes}[a.step](a.radar, a.optical)
