"""Processing behind the Gradio UI (app/demo.py): single chip, before/after change, batch and large scenes.

A chip is handled in two steps: ``infer_chip`` runs the network once (about half a second) and ``render`` turns the stored
probabilities into maps, numbers and files (instant), so moving a slider in the UI never needs the file again.
All uploads are validated (app/floodmap.py, app/tiling.py), read as raster data only and deleted after use.
"""
from __future__ import annotations

import json
import os
import shutil
import tempfile
import time
import zipfile
from dataclasses import replace
from pathlib import Path

import numpy as np
from matplotlib import colormaps
from PIL import Image

from floodmap import (DISCLAIMER, UNSURE_BELOW, FloodMapper, FloodResult, InputError, centre_lat_lon,
                      confidence_to_entropy, validate_and_read, validate_optical, write_geotiff)

WATER = np.array([0, 114, 178]) / 255.0      # Okabe-Ito blue
NEW = np.array([213, 94, 0]) / 255.0         # vermillion: new flooding
RECEDED = np.array([240, 228, 66]) / 255.0   # yellow: water before, land now
UNSURE = np.array([204, 121, 167]) / 255.0   # reddish purple: uncertain
NODATA = np.array([0.85, 0.85, 0.85])
WORK = Path(tempfile.gettempdir()) / "flood_mapper"   # result files offered for download


def workdir(max_age_s: int = 3600) -> Path:
    """New folder for one result; folders older than an hour are removed so nothing piles up on a server."""
    WORK.mkdir(exist_ok=True)
    for old in WORK.iterdir():
        try:
            if time.time() - old.stat().st_mtime > max_age_s:
                shutil.rmtree(old, ignore_errors=True)
        except OSError:
            pass
    return Path(tempfile.mkdtemp(dir=WORK))


def drop(path: str | None) -> None:
    """Delete an uploaded temp file (never keep user data)."""
    if path:
        try:
            os.remove(path)
        except OSError:
            pass


def sar_rgb(s1: np.ndarray) -> np.ndarray:
    """False colour: R = VV, G = VH, B = VV - VH (each stretched)."""
    vv, vh = s1[0], s1[1]
    chans = [np.clip((vv + 25) / 25, 0, 1), np.clip((vh + 32) / 25, 0, 1), np.clip((vv - vh) / 15, 0, 1)]
    return (np.nan_to_num(np.stack(chans, -1), nan=0.0) * 255).astype(np.uint8)


def photo_rgb(look: np.ndarray) -> np.ndarray:
    """True colour picture of a Sentinel-2 image (bands B02, B03, B04 first)."""
    return (np.clip(np.nan_to_num(look[[2, 1, 0]]).transpose(1, 2, 0) / 2500, 0, 1) * 255).astype(np.uint8)


def cmap(a: np.ndarray, name: str, valid: np.ndarray) -> np.ndarray:
    rgb = colormaps[name](np.clip(np.nan_to_num(a), 0, 1))[..., :3]
    rgb[~valid] = NODATA
    return (rgb * 255).astype(np.uint8)


def overlay(vv: np.ndarray, water: np.ndarray, valid: np.ndarray, unsure: np.ndarray | None = None,
            new: np.ndarray | None = None, receded: np.ndarray | None = None) -> np.ndarray:
    g = np.nan_to_num(np.clip((vv + 25) / 25, 0, 1), nan=0.0)
    img = np.repeat(g[..., None], 3, -1) * 0.85
    a = 0.65
    for mask, col in ((water, WATER), (new, NEW), (receded, RECEDED), (unsure, UNSURE)):
        if mask is not None and mask.any():
            img[mask] = (1 - a) * img[mask] + a * col
    img[~valid] = NODATA
    return (img * 255).astype(np.uint8)


def _same_grid(p1: dict, p2: dict) -> bool:
    t1, t2 = p1.get("transform"), p2.get("transform")
    if t1 is None or t2 is None:
        return True
    return abs(t1.c - t2.c) <= abs(t1.a) and abs(t1.f - t2.f) <= abs(t1.e) and p1.get("crs") == p2.get("crs")


LOOKALIKE = ("{pct:.0f} % of this image is mapped as water. Large floods can do this, but dry sand and melting snow look the "
             "same to radar, and the model gets those wrong. Add an image of a normal day: look-alikes are there on both "
             "days, so they do not count as new flooding.")


def lookalike_note(water_frac: float, have_before: bool, limit: float = 0.5) -> str:
    """Warning for scenes that are mostly 'water' and have no before image to tell floods from look-alikes."""
    return LOOKALIKE.format(pct=100 * water_frac) if water_frac > limit and not have_before else ""


def confidence_word(unsure_pct: float) -> str:
    return "Mostly sure" if unsure_pct < 5 else "Partly unsure" if unsure_pct < 20 else "Unsure"


def plain_summary(water_pct: float, water_km2: float, unsure_pct: float | None = None,
                  new_km2: float | None = None) -> str:
    """One or two plain-language sentences for non-specialists, shown above the detailed numbers."""
    s = f"**In short:** about **{water_pct:.0f} %** of the mapped area ({water_km2:.1f} km²) looks like water"
    s += "." if new_km2 is None else f", and **{new_km2:.1f} km²** of it was dry land on the normal day (new flooding)."
    if unsure_pct is not None:
        s += f" The model is **{confidence_word(unsure_pct).lower()}** ({unsure_pct:.0f} % of the area is marked unsure"
        s += (")." if unsure_pct < 5 else ", in purple): check those parts by eye." if unsure_pct < 20 else
              ", in purple): treat this map as a rough guide only.")
    return s


def legend_html(change: bool = False, unsure: bool = True, nodata: bool = False) -> str:
    """Colour key with only the colours that can appear in this map."""
    items = [("#0072b2", "water on both days" if change else "water")]
    if change:
        items += [("#d55e00", "new flooding"), ("#f0e442", "water gone since the normal day")]
    if unsure:
        items.append(("#cc79a7", "model unsure"))
    if nodata:
        items.append(("#d9d9d9", "no data"))
    return "<div class='legend'>" + "".join(
        f"<span><i style='background:{c}'></i>{t}</span>" for c, t in items) + "</div>"


def _label_compare(label_path: str, water: np.ndarray, valid: np.ndarray, vv: np.ndarray):
    """IoU of the model's water against an expert label (-1 = not labelled) and an image of the expert map."""
    import rasterio

    with rasterio.open(label_path) as src:
        lab = src.read(1)
    m = valid & (lab >= 0)
    truth = (lab == 1) & m
    pred = water & m
    union = int((pred | truth).sum())
    iou = float((pred & truth).sum()) / union if union else float("nan")
    return iou, overlay(vv, truth, m)


def stat_cards(report: dict) -> str:
    """Plain result cards (HTML): the answer at a glance."""
    def card(title: str, value: str, sub: str, tone: str = "") -> str:
        return (f'<div class="card {tone}"><div class="card-t">{title}</div><div class="card-v">{value}</div>'
                f'<div class="card-s">{sub}</div></div>')

    cards = [card("Water found", f"{report['water_pct_of_observed']:.0f} %",
                  f"{report['water_km2']:.1f} of {report['observed_km2']:.1f} km²", "blue")]
    if "new_flood_km2" in report:
        cards.append(card("New flooding", f"{report['new_flood_km2']:.1f} km²",
                          "dry land on the normal day", "orange"))
    if "optical_used_pct" in report:
        cards.append(card("Photo used on", f"{report['optical_used_pct']:.0f} %",
                          "of the area; radar only on the rest", "green"))
    if "expert_iou" in report:
        cards.append(card("Match with experts", f"{100 * report['expert_iou']:.0f} %",
                          "overlap of the two water maps (IoU)", "green"))
    if "unsure_pct" in report:
        cards.append(card("Model confidence", confidence_word(report["unsure_pct"]),
                          f"{report['unsure_pct']:.0f} % of the area is below {100 * report['unsure_below']:.0f} % "
                          "confidence", "purple"))
    return '<div class="cards">' + "".join(cards) + "</div>"


def infer_chip(fm: FloodMapper, path: str, before: str | None = None, name: str | None = None,
               label: str | None = None, mc: int = 20, optical: str | None = None) -> dict:
    """Run the network on one 512x512 chip (+ optional normal-day chip, optical image and expert label).

    Returns plain arrays and metadata only, so the uploaded files can be deleted straight away.
    """
    s1, prof = validate_and_read(path)
    look, warn = None, []
    if optical:
        look, oprof = validate_optical(optical)
        if not _same_grid(prof, oprof):
            warn.append("The optical image does not cover exactly the same place, so it was not used.")
            look = None
    scene = {"name": Path(name or path).name, "s1": s1, "profile": prof, "res": fm.predict(s1, prof, int(mc), optical=look),
             "before": None, "label": label, "warnings": warn, "photo": None if look is None else photo_rgb(look)}
    if look is not None and not scene["res"].optical.any():
        warn.append("The optical image has no clear pixel, so this map uses radar only.")
    if np.nanmedian(s1[1]) > np.nanmedian(s1[0]) + 1:
        scene["warnings"].append("Band 2 is brighter than band 1. The order must be VV first, then VH: check the bands.")
    if before:
        b1, bprof = validate_and_read(before)
        if not _same_grid(prof, bprof):
            scene["warnings"].append("The two images do not cover exactly the same place, so the change map is not "
                                     "reliable here.")
        scene["before"] = {"s1": b1, "res": fm.predict(b1, bprof, 0)}
    return scene


def _write_files(res: FloodResult, prof: dict, ov: np.ndarray, report: dict) -> list[str]:
    out = workdir()
    tif, png, js = out / "flood_map.tif", out / "flood_overlay.png", out / "flood_report.json"
    write_geotiff(res, prof, tif)
    Image.fromarray(ov).save(png)
    js.write_text(json.dumps(report, indent=2))
    return [str(tif), str(png), str(js)]


def render(scene: dict, thr: float = 0.5, conf: float = UNSURE_BELOW, files: bool = True) -> dict:
    """Maps, numbers and downloads for a scene at a water threshold and an "unsure below" confidence.

    Returns: overlay (flood map), views {name: image to compare it with}, md, cards, legend, report, files.
    """
    s1, prof, res = scene["s1"], scene["profile"], scene["res"]
    valid, pa, mc_on = res.valid, res.pixel_area_m2 / 1e6, res.mc_samples > 0
    n_valid = max(int(valid.sum()), 1)
    water = (res.prob >= thr) & valid
    res = replace(res, water=water, water_km2=float(water.sum() * pa))
    unsure = valid & (res.uncertainty > confidence_to_entropy(conf)) if mc_on else None
    report = {"input": scene["name"], "threshold": thr, "mc_samples": res.mc_samples, "water_km2": res.water_km2,
              "observed_km2": res.valid_km2, "water_pct_of_observed": 100 * float(water.sum()) / n_valid}
    if unsure is not None:
        report.update({"unsure_below": conf, "unsure_km2": float(unsure.sum() * pa),
                       "unsure_pct": 100 * float(unsure.sum()) / n_valid,
                       "confident_water_km2": float((water & ~unsure).sum() * pa),
                       "mean_uncertainty": float(res.uncertainty[valid].mean()) if valid.any() else 0.0})
    views = {"Radar image": sar_rgb(s1)}
    if scene.get("photo") is not None:
        views["Satellite photo"] = scene["photo"]
    if res.optical is not None:
        report["optical_used_pct"] = 100 * float(res.optical.sum()) / n_valid
    new = receded = None
    if scene["before"]:
        b = scene["before"]["res"]
        was, both = (b.prob >= thr) & b.valid, valid & b.valid
        new, receded = water & ~was & both, was & ~water & both
        report.update({"before_water_km2": float(was.sum() * pa), "new_flood_km2": float(new.sum() * pa),
                       "receded_km2": float(receded.sum() * pa)})
        views["Normal day"] = sar_rgb(scene["before"]["s1"])
    if scene["label"]:
        report["expert_iou"], views["Experts' map"] = _label_compare(scene["label"], water, valid, s1[0])
    views["Chance of water"] = cmap(res.prob, "viridis", valid)
    if mc_on:
        views["Uncertainty"] = cmap(res.uncertainty, "magma", valid)
    centre = centre_lat_lon(prof)
    if centre:
        report["centre_lat_lon"] = [round(v, 5) for v in centre]
    report.update({"inference_ms": 1000 * res.seconds, "disclaimer": DISCLAIMER})
    ov = overlay(s1[0], water if new is None else water & ~new, valid, unsure, new, receded)

    change = scene["before"] is not None
    md = [plain_summary(report["water_pct_of_observed"], res.water_km2, report.get("unsure_pct"),
                        report.get("new_flood_km2")), "", "| Measure | Value |", "|---|---|",
          f"| Water | **{res.water_km2:.2f} km²** of {res.valid_km2:.2f} km² observed "
          f"({report['water_pct_of_observed']:.1f} %) |"]
    if unsure is not None:
        md += [f"| Water the model is sure about | {report['confident_water_km2']:.2f} km² |",
               f"| Area marked unsure (below {100 * conf:.0f} % confidence) | {report['unsure_km2']:.2f} km² |"]
    if change:
        md += [f"| New flooding | **{report['new_flood_km2']:.2f} km²** |",
               f"| Water gone since the normal day | {report['receded_km2']:.2f} km² |",
               f"| Water on the normal day | {report['before_water_km2']:.2f} km² |"]
    if scene["label"]:
        md.append(f"| Overlap with the experts' map (IoU) | {report['expert_iou']:.3f} on this chip; chips vary a lot |")
    if "optical_used_pct" in report:
        md.append(f"| Area where the satellite photo was clear and used too | {report['optical_used_pct']:.0f} % |")
    if centre:
        lat, lon = centre
        md.append(f"| Place | {abs(lat):.3f}° {'N' if lat >= 0 else 'S'}, {abs(lon):.3f}° {'E' if lon >= 0 else 'W'} · "
                  f"[open in a street map](https://www.openstreetmap.org/?mlat={lat:.5f}&mlon={lon:.5f}#map=12/"
                  f"{lat:.5f}/{lon:.5f}) |")
    md.append(f"| Computing time | {1000 * res.seconds:.0f} ms |")
    notes = scene["warnings"] + [lookalike_note(report["water_pct_of_observed"] / 100, change or bool(scene["label"]))]
    cards = stat_cards(report) + "".join(f"<div class='note'>⚠️ {n}</div>" for n in notes if n)
    return {"overlay": ov, "views": views, "md": "\n".join(md), "cards": cards, "report": report,
            "legend": legend_html(change, mc_on, bool((~valid).any())),
            "files": _write_files(res, prof, ov, report) if files else []}


def analyse_chip(fm: FloodMapper, path: str, before: str | None = None, name: str | None = None,
                 label: str | None = None, mc: int = 20, thr: float = 0.5, conf: float = UNSURE_BELOW,
                 files: bool = True, optical: str | None = None) -> dict:
    """infer_chip + render in one call (scripts, tests, gallery thumbnails)."""
    return render(infer_chip(fm, path, before, name, label, mc, optical), thr, conf, files)


def map_batch(fm: FloodMapper, paths: list[str], mc: int = 20, thr: float = 0.5, max_files: int = 20):
    """Several 512x512 chips -> table rows + a zip of GeoTIFFs and a CSV summary."""
    import csv

    if len(paths) > max_files:
        raise InputError(f"At most {max_files} files per batch.")
    out = workdir()
    rows = []
    for p in paths:
        name = Path(p).name
        try:
            s1, prof = validate_and_read(p)
            r = fm.predict(s1, prof, int(mc), float(thr))
            stem = Path(name).stem
            if (out / f"{stem}_flood.tif").exists():  # same file name twice: keep both maps
                stem += f"_{len(rows) + 1}"
            write_geotiff(r, prof, out / f"{stem}_flood.tif")
            rows.append([name, round(r.water_km2, 3), round(r.valid_km2, 3),
                         round(float(100 * r.water.sum() / max(r.valid.sum(), 1)), 2),
                         round(float(r.uncertainty[r.valid].mean()) if r.valid.any() else 0.0, 3), "ok"])
        except InputError as e:
            rows.append([name, None, None, None, None, f"skipped: {e}"])
        finally:
            drop(p)
    head = ["file", "water_km2", "observed_km2", "water_pct", "mean_uncertainty", "status"]
    with open(out / "summary.csv", "w", newline="") as fh:
        csv.writer(fh).writerows([head] + rows)
    z = out / "flood_maps.zip"
    with zipfile.ZipFile(z, "w", zipfile.ZIP_DEFLATED) as zf:
        for f in out.iterdir():
            if f.suffix in (".tif", ".csv"):
                zf.write(f, f.name)
    return head, rows, str(z)


def map_large(fm: FloodMapper, path: str, mc: int, max_mb: float, max_side: int):
    """A large GeoTIFF through the tiling path; returns downsampled previews and the full-resolution GeoTIFF."""
    import rasterio

    from tiling import map_scene

    if os.path.getsize(path) > max_mb * 2**20:
        raise InputError(f"File is larger than {max_mb:.0f} MB.")
    with rasterio.open(path) as src:
        if max(src.height, src.width) > max_side:
            raise InputError(f"Scene side is larger than {max_side} px; use the command-line tool (app/cli.py).")
    out = workdir() / "flood_map_scene.tif"
    s = map_scene(fm, path, out, 64, int(mc), progress=False)
    k = max(1, int(np.ceil(max(s.height, s.width) / 1024)))
    shape = (max(1, s.height // k), max(1, s.width // k))
    with rasterio.open(path) as src:
        vv = src.read(1, out_shape=shape).astype(np.float32)
        if src.nodata is not None:
            vv[vv == src.nodata] = np.nan
    with rasterio.open(out) as src:
        b = src.read(out_shape=(3, *shape))
    valid = b[0] != 255
    md = (f"{plain_summary(100 * s.water_km2 / max(s.valid_km2, 1e-9), s.water_km2)}\n\n"
          f"### Water: **{s.water_km2:.2f} km²** of {s.valid_km2:.2f} km² observed\n"
          f"- scene {s.height}×{s.width} px, {s.tiles} tiles ({s.tiles_skipped} empty), {s.seconds:.1f} s on CPU, "
          f"mean uncertainty {s.mean_uncertainty:.3f}\n- previews are downsampled ×{k}; the GeoTIFF is full "
          "resolution")
    note = lookalike_note(s.water_km2 / max(s.valid_km2, 1e-9), False)
    md += f"\n\n> ⚠️ {note}" if note else ""
    return (overlay(vv, b[0] == 1, valid), cmap(b[1] / 100, "viridis", valid), cmap(b[2] / 100, "magma", valid), md,
            str(out))
