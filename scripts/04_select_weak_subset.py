"""Leakage-safe weak subset selection (spec Section 6.7) -> data/splits/weak_selected.csv.

1. list weak chips (from S1Weak rasters on disk)
2. drop every Bolivia chip (Bolivia must stay completely unseen)
3. drop weak chips whose footprint intersects any valid / test / Bolivia hand chip (EPSG:4326 bounds)
4. stratified (by event, proportional) random sample of N chips with a fixed seed
"""
from __future__ import annotations

import _common  # noqa: F401
import numpy as np
import pandas as pd
import rasterio
from rasterio.warp import transform_bounds
from tqdm import tqdm

from floodkd.io import event_of, hand_path, load_splits
from floodkd.utils import data_path, load_config

M_PER_DEG = 111_320.0


def bounds_4326(path) -> tuple[float, float, float, float]:
    with rasterio.open(path) as src:
        b = src.bounds
        if src.crs and src.crs.to_epsg() != 4326:
            return transform_bounds(src.crs, "EPSG:4326", *b, densify_pts=21)
        return b.left, b.bottom, b.right, b.top


def intersects(a: np.ndarray, B: np.ndarray, buf: float) -> np.ndarray:
    """a: (4,) box; B: (N,4) boxes [minx, miny, maxx, maxy]; strict overlap test with buffer (deg)."""
    return ~((a[2] + buf <= B[:, 0]) | (a[0] - buf >= B[:, 2]) | (a[3] + buf <= B[:, 1]) | (a[1] - buf >= B[:, 3]))


def main() -> None:
    args = _common.base_parser(__doc__).parse_args()
    cfg = load_config(args.config, args.set)
    raw = data_path(cfg, "raw")
    wc = cfg["weak"]
    splits = load_splits(data_path(cfg, "splits"))

    files = sorted((raw / "WeaklyLabeled" / "S1Weak").glob("*_S1Weak.tif"))
    manifest = pd.read_csv(data_path(cfg, "splits") / "weak_manifest.csv")
    n_listed = int((manifest.folder == "S1Weak").sum())
    print(f"[1] weak chips listed in bucket: {n_listed}; on disk: {len(files)}")
    if len(files) != n_listed:
        raise SystemExit("S1Weak download incomplete - rerun scripts/00_download.py --what weak --folders S1Weak")
    s2_ids = set(manifest[manifest.folder == "S2Weak"].chip_id)

    rows = []
    for f in tqdm(files, desc="bounds"):
        cid = f.name.rsplit("_", 1)[0]
        rows.append({"chip_id": cid, "event": event_of(cid), **dict(zip(("minx", "miny", "maxx", "maxy"), bounds_4326(f)))})
    df = pd.DataFrame(rows)
    df["has_s2"] = df.chip_id.isin(s2_ids)
    n0 = len(df)
    df = df[df.has_s2]
    print(f"    paired with S2Weak: {len(df)} (dropped {n0 - len(df)} unpaired)")

    n1 = len(df)
    df = df[~df.event.isin(wc["exclude_events"])]
    print(f"[2] after excluding events {wc['exclude_events']}: {len(df)} (dropped {n1 - len(df)})")

    held = splits["valid"] + splits["test"] + splits["bolivia"]
    hb = np.array([bounds_4326(hand_path(raw, c, "S1Hand")) for c in tqdm(held, desc="held-out bounds")])
    fx = data_path(cfg, "splits").parents[1] / "tests" / "fixtures" / "heldout_bounds.csv"
    pd.DataFrame(hb, columns=["minx", "miny", "maxx", "maxy"]).assign(chip_id=held).to_csv(fx, index=False)
    buf = float(wc.get("overlap_buffer_m", 0.0)) / M_PER_DEG
    boxes = df[["minx", "miny", "maxx", "maxy"]].to_numpy()
    overlap = np.array([intersects(b, hb, buf).any() for b in boxes])
    n2 = len(df)
    df = df[~overlap].copy()
    print(f"[3] after removing footprint overlap with {len(held)} valid/test/Bolivia chips: {len(df)} "
          f"(dropped {n2 - len(df)})")

    n = int(wc["n_chips"])
    rng = np.random.default_rng(int(wc["seed"]))
    counts = df.event.value_counts()
    alloc = (counts / counts.sum() * n).round().astype(int)
    while alloc.sum() != min(n, len(df)):  # fix rounding drift
        diff = min(n, len(df)) - alloc.sum()
        ev = (counts / counts.sum() * n - alloc).sort_values(ascending=diff < 0).index[0]
        alloc[ev] += int(np.sign(diff))
    picks = []
    for ev, k in alloc.sort_index().items():
        sub = df[df.event == ev].sort_values("chip_id")
        picks.append(sub.iloc[np.sort(rng.choice(len(sub), min(k, len(sub)), replace=False))])
    sel = pd.concat(picks).sort_values("chip_id").reset_index(drop=True)
    print(f"[4] stratified sample: {len(sel)} chips")
    print(sel.event.value_counts().sort_index().to_string())
    out = data_path(cfg, "weak_selected")
    sel[["chip_id", "event", "minx", "miny", "maxx", "maxy"]].to_csv(out, index=False)
    pool = data_path(cfg, "splits") / "weak_pool_after_filter.csv"
    df.to_csv(pool, index=False)
    print("->", out)


if __name__ == "__main__":
    main()
