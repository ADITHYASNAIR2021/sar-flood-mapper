"""Build the showcase folder demo/ from the shipped app model and the logged result tables.

    python scripts/31_build_demo.py

Writes
  demo/gallery/<sample>.png    radar or photo | water / change map | uncertainty, made by the app models (app code path)
  demo/gallery/<sample>.json   the app's JSON report for that sample
  demo/figures/*.png           copies of the key result figures
  demo/index.html              offline showcase page (numbers read from app/model/card.json and results/tables)
Runs on CPU in about a minute; needs only the app requirements (app/requirements.txt) plus pandas.
"""
from __future__ import annotations

import html
import json
import shutil
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
APP, DEMO, TAB, FIG = ROOT / "app", ROOT / "demo", ROOT / "results" / "tables", ROOT / "results" / "figures"
sys.path.insert(0, str(APP))
from cases import NAMES  # noqa: E402
from floodmap import DISCLAIMER, FloodMapper  # noqa: E402
from ui_core import analyse_chip  # noqa: E402

FIGURES = [("pipeline.png", "How it works: optical teacher → radar student → calibrated small model"),
           ("qualitative.png", "Sen1Floods11 test chips: label vs student"),
           ("ablation_bars.png", "Ablations over 3 seeds"),
           ("reliability_diagram.png", "Calibration: predicted probability vs observed frequency"),
           ("risk_coverage.png", "Uncertainty: error rate when the most uncertain pixels are left out"),
           ("external_valencia_2024.png", "Unseen flood: Valencia, Spain, Nov 2024"),
           ("external_kakhovka_2023.png", "Unseen flood: Kherson, Ukraine, Jun 2023 (dam breach)"),
           ("external_porto_alegre_2024.png", "Unseen flood: Porto Alegre, Brazil, May 2024"),
           ("external_pakistan_sindh_2022.png", "Unseen flood: Sindh, Pakistan, Sep 2022"),
           ("external_sylhet_2022.png", "Unseen flood under full cloud: Sylhet, Bangladesh, Jun 2022"),
           ("stress_tests.png", "Stress tests where no flood exists (deserts, snow, mountains, city)"),
           ("failures.png", "Failure cases")]


def gallery(fm: FloodMapper) -> list[dict]:
    out, items = DEMO / "gallery", []
    out.mkdir(parents=True, exist_ok=True)
    for f, label in NAMES.items():
        p = APP / "samples" / f
        if not p.exists():
            continue
        normal = p.with_name(f.replace("_flood.tif", "_normal.tif"))
        before = str(normal) if f.endswith("_flood.tif") and normal.exists() else None
        photo = p.with_name(f.replace("_flood.tif", "_optical.tif"))
        photo = str(photo) if f.endswith("_flood.tif") and photo.exists() else None
        r = analyse_chip(fm, str(p), before, f, files=False, optical=photo)
        rep = r["report"]
        fig, ax = plt.subplots(1, 3, figsize=(13.5, 4.8), constrained_layout=True)
        first = "Satellite photo" if photo else "Radar image"
        for a, im, t in zip(ax, (r["views"][first], r["overlay"], r["views"]["Uncertainty"]),
                            ("Satellite photo (radar is used under cloud)" if photo else "Radar (VV, VH, VV − VH)",
                                                 "Water (blue)" + (", new flooding (orange), receded (yellow)" if before
                                                                   else "") + ", unsure (purple)",
                                                 "Uncertainty (bright = unsure)")):
            a.imshow(im)
            a.set_title(t, fontsize=10)
            a.axis("off")
        fig.suptitle(f"{label}: water {rep['water_km2']:.1f} km² of {rep['observed_km2']:.1f} km²"
                     + (f", new flooding {rep['new_flood_km2']:.1f} km²" if before else ""), fontsize=12)
        stem = Path(f).stem
        fig.savefig(out / f"{stem}.png", dpi=110)
        plt.close(fig)
        (out / f"{stem}.json").write_text(json.dumps(rep, indent=2))
        items.append({"file": f"gallery/{stem}.png", "label": label, **rep})
        print("gallery:", stem)
    return items


def figures() -> list[tuple[str, str]]:
    out = DEMO / "figures"
    out.mkdir(parents=True, exist_ok=True)
    kept = []
    for f, cap in FIGURES:
        if (FIG / f).exists():
            shutil.copy(FIG / f, out / f)
            kept.append((f"figures/{f}", cap))
    return kept


def table(rows: list[list], head: list[str]) -> str:
    th = "".join(f"<th>{html.escape(h)}</th>" for h in head)
    tr = "".join("<tr>" + "".join(f"<td>{c}</td>" for c in r) + "</tr>" for r in rows)
    return f"<table><thead><tr>{th}</tr></thead><tbody>{tr}</tbody></table>"


def page(items: list[dict], figs: list[tuple[str, str]]) -> str:
    info = json.loads((APP / "model" / "card.json").read_text())
    card, both, new = info["metrics"], info.get("metrics_photo") or {}, info.get("final_floods") or {}
    cases = json.loads((APP / "model" / "case_studies.json").read_text(encoding="utf-8")) if new else []

    def m(d: dict, *k: str) -> str:
        for x in k:
            d = d.get(x) or {}
        return f"{d:.3f}" if isinstance(d, float) else "–"
    fam = pd.read_csv(TAB / "t13_families.csv").set_index(["family", "split"])
    def g(f: str, s: str, k: str = "water_iou") -> float:
        return float(fam.loc[(f, s), k]) if (f, s) in fam.index else float("nan")
    main = table([
        ["Optical teacher (Prithvi-EO-2.0-300M, Sentinel-2)", "–", f"{g('TEACHER_S2', 'test'):.3f}",
         f"{g('TEACHER_S2', 'bolivia'):.3f}", "300 M", "needs clear sky"],
        ["Radar student, no distillation (3 seeds)", f"{g('NO_F3', 'valid'):.3f}", f"{g('NO_F3', 'test'):.3f}",
         f"{g('NO_F3', 'bolivia'):.3f}", "6.7 M", "–"],
        ["<b>Radar student + distillation (3 seeds)</b>", f"<b>{g('FULL', 'valid'):.3f}</b>",
         f"<b>{g('FULL', 'test'):.3f}</b>", f"<b>{g('FULL', 'bolivia'):.3f}</b>", "6.7 M", "–"],
        ["<b>This app, radar only</b>", "–", f"<b>{m(card, 'test', 'water_iou')}</b>",
         f"<b>{m(card, 'bolivia', 'water_iou')}</b>", "6.7 M", "INT8, 6.9 MB, any CPU"],
        ["<b>This app, radar + photo</b>", "–", f"<b>{m(both, 'test', 'water_iou')}</b>",
         f"<b>{m(both, 'bolivia', 'water_iou')}</b>", "2 × 6.7 M", "photo model FP16, 13.4 MB"]],
        ["Model", "Valid IoU", "Test IoU", "Bolivia IoU (unseen event)", "Params", "Note"])
    n = new.get("n", 0)
    extab = table([[html.escape(c["place"]), f"{c['both']:.3f}", f"{c['radar']:.3f}", f"{100 * c['both_accuracy']:.1f} %"]
                   for c in cases]
                  + [[f"<b>Mean of {n}</b>", f"<b>{m(new, 'both', 'iou')}</b>", f"<b>{m(new, 'radar', 'iou')}</b>",
                      f"<b>{100 * new['both']['accuracy']:.1f} %</b>"]] if new else [],
                  ["New flood (2022-2025)", "IoU, radar + photo", "IoU, radar only", "Pixels correct, radar + photo"])
    sttab = table([[html.escape(k), f"{v['radar']:.1f} %", "–" if v["both"] is None else f"{v['both']:.1f} %"]
                   for k, v in (info.get("false_water_pct") or {}).items()],
                  ["Place without a flood", "False water, radar only", "False water, radar + photo"])
    gal = "".join(f'<figure><img src="{i["file"]}" alt="{html.escape(i["label"])}: water map" loading="lazy">'
                  f'<figcaption>{html.escape(i["label"])}: water {i["water_km2"]:.1f} km² '
                  f'({i["water_pct_of_observed"]:.0f} %)'
                  + (f', new flooding {i["new_flood_km2"]:.1f} km²' if "new_flood_km2" in i else "")
                  + "</figcaption></figure>" for i in items)
    figs_html = "".join(f'<figure><img src="{f}" alt="{html.escape(c)}" loading="lazy"><figcaption>{html.escape(c)}'
                        "</figcaption></figure>" for f, c in figs)
    return f"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>SAR Flood Mapper: showcase</title>
<style>
body {{font-family: system-ui, Segoe UI, sans-serif; font-size: 18px; line-height: 1.55; max-width: 1180px;
      margin: 0 auto; padding: 24px; color: #111; background: #fff;}}
h1 {{font-size: 2rem; margin-bottom: .2rem;}} h2 {{margin-top: 2.2rem; border-bottom: 3px solid #0072b2;}}
.note {{border-left: 6px solid #b00020; background: #fff4f4; color: #5c0010; padding: 8px 14px; font-weight: 600;}}
.big {{display: flex; flex-wrap: wrap; gap: 14px; margin: 18px 0;}}
.big div {{flex: 1 1 200px; border: 2px solid #0072b2; border-radius: 10px; padding: 12px 16px;}}
.big b {{display: block; font-size: 1.9rem; color: #0072b2;}}
table {{border-collapse: collapse; width: 100%; margin: 12px 0; font-size: 16px;}}
th, td {{border: 1px solid #999; padding: 6px 9px; text-align: left;}} th {{background: #e8f1f8;}}
figure {{margin: 18px 0;}} img {{max-width: 100%; border: 1px solid #ccc;}} figcaption {{font-size: 16px; color: #333;}}
code, pre {{background: #f3f3f3; padding: 2px 6px; border-radius: 4px;}} pre {{padding: 10px; overflow-x: auto;}}
a {{color: #0050a0;}}
@media (prefers-color-scheme: dark) {{ body {{background: #111; color: #eee;}} th {{background: #1d2e3b;}}
  figcaption {{color: #ccc;}} code, pre {{background: #222;}} a {{color: #7cc4ff;}} }}
</style></head><body>
<h1>🛰️ SAR Flood Mapper</h1>
<p>Flood water maps from <b>Sentinel-1 radar</b>, which sees through clouds and at night, and from a <b>Sentinel-2 photo</b>
wherever the sky was clear. Two 6.7 M-parameter networks learned from a 300 M-parameter foundation model (Prithvi-EO-2.0) and run on
an ordinary CPU.</p>
<p class="note">{html.escape(DISCLAIMER)}</p>
<div class="big">
<div><b>{m(new, 'both', 'iou')[:4]}</b>mean water IoU on {n} new floods with radar + photo ({m(new, 'radar', 'iou')[:4]} with radar only)</div>
<div><b>{m(both, 'test', 'water_iou')[:4]}</b>IoU on the expert-labelled test set, radar + photo ({m(card, 'test', 'water_iou')[:4]} radar only)</div>
<div><b>{m(both, 'bolivia', 'water_iou')[:4]}</b>IoU on Bolivia, a flood never seen in training ({m(card, 'bolivia', 'water_iou')[:4]} radar only)</div>
<div><b>20 MB</b>both models together; no GPU needed</div>
</div>
<h2>Try it</h2>
<pre>Windows:        .\\demo\\run_demo.ps1
macOS / Linux:  bash demo/run_demo.sh</pre>
<p>Then open <a href="http://127.0.0.1:7860">http://127.0.0.1:7860</a>, and click any example picture. See <code>README.md</code> in this folder for a 5-minute presentation script.</p>
<h2>Accuracy</h2>{main}
<p>IoU = overlap between predicted and true water (1 = perfect). Full numbers, formulas and every experiment:
<code>docs/RESULTS.md</code>.</p>
<h2>New floods the model never saw</h2>{extab}
<p>These floods were never used for training or any choice and were scored once. The reference is a water index of the same photo, on
cloud-free pixels, so it favours the photo. Under full cloud only the radar score applies.</p>
<h2>Where it fails: places without floods</h2>{sttab}
<p>Dry sand and melting snow look like calm water to radar. A clear photo solves the deserts but not the snow. The app warns when most of
a scene is "water" and no <i>before</i> image is given.</p>
<h2>Example maps (made by the app)</h2>{gal}
<h2>Key figures</h2>{figs_html}
<p>Data: Sen1Floods11 (Bonafilia et al., CVPR-W 2020); Microsoft Planetary Computer Sentinel-1 RTC / Sentinel-2 L2A.
Contains modified Copernicus Sentinel data. Teacher: Prithvi-EO-2.0 (IBM / NASA, Apache-2.0).</p>
</body></html>
"""


def main() -> None:
    DEMO.mkdir(exist_ok=True)
    items = gallery(FloodMapper(threads=4))
    figs = figures()
    (DEMO / "index.html").write_text(page(items, figs), encoding="utf-8")
    print(f"{len(items)} gallery maps, {len(figs)} figures -> {DEMO / 'index.html'}")


if __name__ == "__main__":
    main()
