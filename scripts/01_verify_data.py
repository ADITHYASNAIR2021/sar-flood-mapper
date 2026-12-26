"""Verify the hand-labelled Sen1Floods11 download (spec Section 6.5). Exits non-zero on any violation.

Writes results/data_report.csv (per chip) and results/data_report_summary.csv (per split/event),
and prints the band descriptions found in the files ([VERIFY] items).
"""
from __future__ import annotations

import sys

import _common  # noqa: F401
import numpy as np
import pandas as pd
import rasterio
from tqdm import tqdm

from floodkd.io import event_of, hand_path, load_splits
from floodkd.utils import data_path, load_config

EXPECTED = {"train": 252, "valid": 89, "test": 90, "bolivia": 15}


def main() -> None:
    args = _common.base_parser(__doc__).parse_args()
    cfg = load_config(args.config, args.set)
    raw, out = data_path(cfg, "raw"), data_path(cfg, "results")
    errors: list[str] = []

    # ---- file counts / id coverage
    ids_by_kind = {}
    for kind in ("S1Hand", "S2Hand", "LabelHand"):
        files = sorted((raw / "HandLabeled" / kind).glob("*.tif"))
        ids_by_kind[kind] = {f.name.rsplit("_", 1)[0] for f in files}
        print(f"{kind}: {len(files)} files")
        if len(files) != 446:
            errors.append(f"{kind} has {len(files)} files, expected 446")
    all_ids = set.intersection(*ids_by_kind.values())
    if len(all_ids) != 446:
        errors.append(f"only {len(all_ids)} chip ids present in all three hand folders")

    # ---- splits
    splits = load_splits(data_path(cfg, "splits"))
    for s, n in EXPECTED.items():
        print(f"split {s}: {len(splits[s])} ids")
        if len(splits[s]) != n:
            errors.append(f"split {s} has {len(splits[s])} ids, expected {n}")
    seen: dict[str, str] = {}
    for s, ids in splits.items():
        for c in ids:
            if c in seen:
                errors.append(f"id {c} in both {seen[c]} and {s}")
            seen[c] = s
    if set(seen) != all_ids:
        errors.append(f"split union ({len(seen)}) != hand ids ({len(all_ids)}); "
                      f"missing {sorted(all_ids - set(seen))[:5]}, extra {sorted(set(seen) - all_ids)[:5]}")

    # ---- band descriptions ([VERIFY])
    some = sorted(all_ids)[0]
    for kind in ("S1Hand", "S2Hand", "LabelHand"):
        with rasterio.open(hand_path(raw, some, kind)) as src:
            print(f"[VERIFY] {kind} {some}: count={src.count} dtypes={set(src.dtypes)} crs={src.crs} "
                  f"nodata={src.nodata} descriptions={src.descriptions}")

    # ---- per-chip checks
    rows = []
    for cid in tqdm(sorted(all_ids), desc="verify"):
        metas, arrs = {}, {}
        for kind in ("S1Hand", "S2Hand", "LabelHand"):
            with rasterio.open(hand_path(raw, cid, kind)) as src:
                metas[kind] = (src.count, src.dtypes[0], src.width, src.height, src.crs, src.transform)
                arrs[kind] = src.read()
        c1, d1, w1, h1, crs1, tr1 = metas["S1Hand"]
        c2, d2, w2, h2, crs2, tr2 = metas["S2Hand"]
        c3, d3, w3, h3, crs3, tr3 = metas["LabelHand"]
        if (w1, h1, w2, h2, w3, h3) != (512,) * 6:
            errors.append(f"{cid}: size {(w1, h1, w2, h2, w3, h3)}")
        if c1 != 2 or d1 != "float32":
            errors.append(f"{cid}: S1 count/dtype {c1}/{d1}")
        if c2 != 13:
            errors.append(f"{cid}: S2 count {c2}")
        if c3 != 1:
            errors.append(f"{cid}: label count {c3}")
        if not (crs1 == crs2 == crs3):
            errors.append(f"{cid}: CRS mismatch {crs1} {crs2} {crs3}")
        if not (tr1.almost_equals(tr2, 1e-9) and tr1.almost_equals(tr3, 1e-9)):
            errors.append(f"{cid}: geotransform mismatch")
        lab = arrs["LabelHand"][0]
        vals = set(np.unique(lab).tolist())
        if not vals <= {-1, 0, 1}:
            errors.append(f"{cid}: label values {vals}")
        s1 = arrs["S1Hand"]
        nan = ~np.isfinite(s1).all(0)
        labelled = lab != -1
        rows.append({
            "chip_id": cid, "split": seen.get(cid, "?"), "event": event_of(cid),
            "s1_nan_pct": 100 * nan.mean(), "label_nodata_pct": 100 * (~labelled).mean(),
            "water_pct_of_labelled": 100 * (lab == 1).sum() / max(labelled.sum(), 1),
            "n_labelled": int(labelled.sum()), "n_water": int((lab == 1).sum()),
            "s2_dtype": d2, "s2_zero_pct": 100 * (arrs["S2Hand"] == 0).all(0).mean(),
            "vv_median": float(np.nanmedian(s1[0])), "vh_median": float(np.nanmedian(s1[1])),
        })

    df = pd.DataFrame(rows)
    out.mkdir(parents=True, exist_ok=True)
    df.to_csv(out / "data_report.csv", index=False)
    g = df.groupby(["split", "event"]).agg(chips=("chip_id", "count"), s1_nan_pct=("s1_nan_pct", "mean"),
                                           label_nodata_pct=("label_nodata_pct", "mean"),
                                           n_labelled=("n_labelled", "sum"), n_water=("n_water", "sum")).reset_index()
    g["water_pct"] = 100 * g.n_water / g.n_labelled
    tot = df.groupby("split").agg(chips=("chip_id", "count"), n_labelled=("n_labelled", "sum"),
                                  n_water=("n_water", "sum"), s1_nan_pct=("s1_nan_pct", "mean"),
                                  label_nodata_pct=("label_nodata_pct", "mean")).reset_index()
    tot["water_pct"] = 100 * tot.n_water / tot.n_labelled
    tot["event"] = "ALL"
    summ = pd.concat([g, tot], ignore_index=True)
    summ.to_csv(out / "data_report_summary.csv", index=False)
    print(tot.to_string(index=False))
    print(f"S2 dtypes seen: {df.s2_dtype.unique().tolist()}")

    if errors:
        print(f"\nFAILED with {len(errors)} errors:")
        for e in errors[:50]:
            print("  -", e)
        sys.exit(1)
    print("\nALL CHECKS PASSED")


if __name__ == "__main__":
    main()
