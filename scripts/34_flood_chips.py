"""Training chips for the second generation of models (docs/DEVIATIONS.md D43):

  * `--kind flood`: the 16 floods of 2021-2026 that were scored in D27 / D41 are cut into 512x512 chips and become
    TRAINING data (they can no longer serve as a test; the final test uses other floods, scripts/35_fusion.py).
    Label: 1 / 0 where the Sentinel-2 water index (MNDWI > 0) and the Prithvi teacher (p >= 0.3) agree on a clear pixel,
    -1 (ignored) where they disagree, under cloud, or without radar. Teacher map: Prithvi probability, valid on the same pixels.
  * `--kind optical`: the 6 Prithvi bands of every chip used by the optical student (hand splits, the 1,000 weak chips,
    the flood chips), cached in the layout of data/processed so that the same training loop reads them.

    python scripts/34_flood_chips.py [--kind flood|optical|all]

Outputs: data/processed/flood/FLD_<event>_<k>.npz, data/teacher/FLD_*.npz, data/splits/flood_chips.csv,
data/processed_s2/<split>/<id>.npz (key "s1" holds the 6 optical bands), data/stats_s2.json. Contains modified Copernicus Sentinel data.
"""
from __future__ import annotations

import argparse
import importlib.util
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import _common  # noqa: F401
import numpy as np
import pandas as pd
import rasterio

from floodkd.io import hand_path, load_splits, weak_path
from floodkd.utils import ROOT, save_json

PROC, PROC2, TEACH, SPLITS = (ROOT / "data" / d for d in ("processed", "processed_s2", "teacher", "splits"))
BANDS = [2, 3, 4, 9, 12, 13]  # 1-based: B2, B3, B4, B8A, B11, B12 of the 13-band Sen1Floods11 chips
N = 3072


def _ext():
    spec = importlib.util.spec_from_file_location("ext", ROOT / "scripts" / "24_external_case_study.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def flood() -> None:
    ext, rows = _ext(), []
    (PROC / "flood").mkdir(parents=True, exist_ok=True)
    (PROC2 / "flood").mkdir(parents=True, exist_ok=True)
    events = [e for e, ev in ext.EVENTS.items() if ev["s2"] and ev["set"] in (ext.FIRST, ext.SECOND)]
    for i, name in enumerate(events):
        d = ROOT / "data" / "external" / name
        s1 = rasterio.open(d / "s1_flood.tif").read()
        _, b3, _, b11, scl = rasterio.open(d / "s2_ref.tif").read()
        s2 = rasterio.open(d / "s2_teacher.tif").read()
        p = np.nan_to_num(rasterio.open(ROOT / "results" / "external" / name / "teacher_prob.tif").read(1))
        clear = np.isfinite(scl) & ~np.isin(scl, ext.CLOUDY) & np.isfinite(b3) & np.isfinite(b11) & np.isfinite(s2).all(0)
        water = (b3 - b11) / (b3 + b11 + 1e-6) > 0
        ok = clear & (water == (p >= 0.3))
        label = np.where(ok, water, -1).astype(np.int8)
        kept = 0
        for y in range(0, N, 512):
            for x in range(0, N, 512):
                w = (slice(y, y + 512), slice(x, x + 512))
                fin = np.isfinite(s1[(slice(None), *w)]).all(0)
                if (fin & ok[w]).mean() < 0.10:
                    continue
                cid = f"FLD_{name}_{y // 512}{x // 512}"
                np.savez_compressed(PROC / "flood" / f"{cid}.npz", s1=s1[(slice(None), *w)].astype(np.float16), label=label[w])
                np.savez_compressed(PROC2 / "flood" / f"{cid}.npz", s1=(s2[(slice(None), *w)] * 1e-4).astype(np.float16),
                                    label=label[w])
                np.savez_compressed(TEACH / f"{cid}.npz", p_t=np.rint(p[w] * 255).astype(np.uint8),
                                    c_t=np.rint(np.abs(2 * p[w] - 1) * 255).astype(np.uint8),
                                    cloud=np.zeros((512, 512), np.uint8), s2_valid=ok[w])
                rows.append({"chip_id": cid, "event": name, "fold": i % 4, "water_pct": 100 * float((label[w] == 1).mean())})
                kept += 1
        print(f"{name}: fold {i % 4}, {kept} chips, index and teacher agree on {100 * ok[clear].mean():.1f}% of clear pixels", flush=True)
    pd.DataFrame(rows).round(2).to_csv(SPLITS / "flood_chips.csv", index=False)


def _optical_job(a: tuple[str, str, str]) -> None:
    src, lab, dst = (Path(p) for p in a)
    if dst.exists():
        return
    with rasterio.open(src) as f:
        s2 = f.read(BANDS).astype(np.float32) * 1e-4
    s2[:, ~np.isfinite(s2).all(0) | (s2 <= 0).all(0)] = np.nan
    out = {"s1": s2.astype(np.float16)}
    if lab.is_file():
        out["label"] = np.load(lab)["label"]
    dst.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(dst, **out)


def optical() -> None:
    raw = ROOT / "data" / "raw"
    jobs = [(str(hand_path(raw, c, "S2Hand")), str(PROC / s / f"{c}.npz"), str(PROC2 / s / f"{c}.npz"))
            for s, ids in load_splits(SPLITS).items() for c in ids]
    jobs += [(str(weak_path(raw, c, "S2Weak")), "none", str(PROC2 / "weak" / f"{c}.npz"))
             for c in pd.read_csv(SPLITS / "weak_selected.csv").chip_id]
    with ProcessPoolExecutor(8) as ex:
        list(ex.map(_optical_job, jobs, chunksize=8))
    px = np.concatenate([np.clip(np.load(PROC2 / "train" / f"{c}.npz")["s1"][:, ::16, ::16].reshape(6, -1).astype(np.float32), 0, 1)
                         for c in load_splits(SPLITS)["train"]], 1)
    save_json({"mean": np.nanmean(px, 1).tolist(), "std": np.nanstd(px, 1).tolist()}, ROOT / "data" / "stats_s2.json")
    print(f"optical cache: {len(jobs)} chips -> {PROC2}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--kind", choices=["flood", "optical", "all"], default="all")
    k = ap.parse_args().kind
    if k in ("flood", "all"):
        flood()
    if k in ("optical", "all"):
        optical()
