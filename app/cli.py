"""Batch flood mapping of Sentinel-1 chips on CPU (INT8 ONNX).

    python app/cli.py input_dir_or_file.tif --out outputs/ [--mc 20] [--threads 4] [--overlap 64]

For every valid 2-band (VV, VH dB) GeoTIFF writes <name>_flood.tif (water / probability / uncertainty bands,
same georeference) and a summary CSV with water area. 512x512 chips are mapped in one pass; any other size
(e.g. a whole Sentinel-1 scene) is mapped with overlapping 512x512 tiles and blended seams (app/tiling.py).
Invalid files are skipped with the validation message.
"""
from __future__ import annotations

import argparse
import csv
from pathlib import Path

from floodmap import DISCLAIMER, FloodMapper, InputError, validate_and_read, validate_optical, write_geotiff
from tiling import map_scene


def is_chip(path: Path) -> bool:
    """True for a 512x512 raster (single-pass path); anything unreadable is also routed there to get its error."""
    import rasterio

    try:
        with rasterio.open(path) as src:
            return (src.height, src.width) == (512, 512)
    except Exception:  # noqa: BLE001
        return True


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("inputs", nargs="+", type=Path)
    ap.add_argument("--out", type=Path, default=Path("flood_outputs"))
    ap.add_argument("--mc", type=int, default=20, help="MC-dropout samples (0 disables uncertainty)")
    ap.add_argument("--threads", type=int, default=None)
    ap.add_argument("--overlap", type=int, default=64, help="tile overlap in pixels for scenes larger than 512x512")
    ap.add_argument("--optical", type=Path, default=None, help="Sentinel-2 L2A image of the same pixels (7 bands: B02, "
                    "B03, B04, B8A, B11, B12, SCL); only with one input file. Used where it is clear")
    args = ap.parse_args()
    files: list[Path] = []
    for p in args.inputs:
        files += sorted(p.glob("*.tif*")) if p.is_dir() else [p]
    if args.optical and len(files) != 1:
        ap.error("--optical needs exactly one radar file")
    args.out.mkdir(parents=True, exist_ok=True)
    fm = FloodMapper(threads=args.threads)
    print(DISCLAIMER)
    rows = []
    for f in files:
        out = args.out / f"{f.stem}_flood.tif"
        if f.suffix.lower() in (".tif", ".tiff") and not is_chip(f):
            try:
                print(f"{f.name}: large scene, tiling")
                s = map_scene(fm, f, out, args.overlap, args.mc, optical=args.optical)
            except InputError as e:
                print(f"skip {f.name}: {e}")
                continue
            rows.append({"file": f.name, "water_km2": round(s.water_km2, 4), "valid_km2": round(s.valid_km2, 4),
                         "water_pct_of_valid": round(100 * s.water_km2 / max(s.valid_km2, 1e-9), 2),
                         "mean_uncertainty": round(s.mean_uncertainty, 4), "seconds": round(s.seconds, 3),
                         "size": f"{s.height}x{s.width}", "tiles": s.tiles})
            print(rows[-1])
            continue
        try:
            arr, prof = validate_and_read(f)
            look = validate_optical(args.optical)[0] if args.optical else None
        except InputError as e:
            print(f"skip {f.name}: {e}")
            continue
        r = fm.predict(arr, prof, args.mc, optical=look)
        write_geotiff(r, prof, out)
        rows.append({"file": f.name, "water_km2": round(r.water_km2, 4), "valid_km2": round(r.valid_km2, 4),
                     "water_pct_of_valid": round(float(100 * r.water.sum() / max(r.valid.sum(), 1)), 2),
                     "mean_uncertainty": round(float(r.uncertainty[r.valid].mean()) if r.valid.any() else 0, 4),
                     "seconds": round(r.seconds, 3), "size": "512x512", "tiles": 1})
        print(rows[-1])
    if rows:
        with open(args.out / "summary.csv", "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
    print(f"{len(rows)}/{len(files)} files processed -> {args.out}")


if __name__ == "__main__":
    main()
