"""Static page content of the app (app/demo.py): styling, header, accuracy page and explanation page.

Every score is read from app/model/card.json and case_studies.json, which scripts/19_package_app.py writes from logged
results. A missing score shows as "n/a", never as a typed-in number.
"""
from __future__ import annotations

import html
import json

from floodmap import DISCLAIMER, MODEL_DIR

CSS = """
.gradio-container {min-width: 0 !important; max-width: min(1440px, 100vw) !important; margin: auto !important;}
.gradio-container .main, .gradio-container .wrap, .gradio-container main {min-width: 0 !important; max-width: 100%;}
@media (max-width: 640px) {  /* phones: small margins, all four tabs on one line */
  .gradio-container .main.fillable {padding: 12px !important;} .tab-container button {padding: 0 9px !important;}
}
#hero {display: flex; flex-wrap: wrap; align-items: flex-end; justify-content: space-between; gap: 8px 32px;}
#hero h1 {font-size: 1.75rem; margin: 0 0 .2rem;} #hero p {margin: 0; font-size: 1.02rem; max-width: 46rem;}
#hero p.by {margin-top: .3rem; font-size: .9rem; opacity: .85;}
#hero p.by a, #hero p.by a:visited {color: inherit !important; text-decoration: underline;}
.badges {display: flex; flex-wrap: wrap; gap: 6px;}
.badges span {padding: 4px 12px; border-radius: 999px; font-size: .88rem; font-weight: 600;
  background: var(--color-accent-soft); border: 1px solid var(--border-color-primary);}
.warnbar {border-left: 5px solid #d55e00; padding: 6px 12px; font-size: .92rem; border-radius: 4px;
  background: color-mix(in srgb, #d55e00 12%, transparent);}
.group-title {font-weight: 700; margin: 2px 0 0;} .group-title small {font-weight: 400; opacity: .8;}

.html-container {padding: 0 !important;}
#ex-list {gap: 8px;} #ex-list .group-title {margin-top: 6px;}
/* example pictures: whole caption under the picture, no overlay */
.cases .grid-wrap {overflow: visible !important; min-height: 0 !important; max-height: none !important; padding: 0 !important;}
.cases button.gallery-lg, .cases .thumbnail-lg {aspect-ratio: auto !important; height: auto !important;
  border-radius: 10px; overflow: hidden; display: flex; flex-direction: column;}
.cases img {aspect-ratio: 1 / 1; width: 100%; height: auto !important; object-fit: cover;}
.cases .caption-label {position: static !important; max-width: none !important; width: 100%; white-space: normal !important;
  text-align: center; border: 0; border-radius: 0; padding: 5px 4px; font-size: .84rem; line-height: 1.2;
  background: var(--block-background-fill); color: var(--body-text-color); overflow: visible; -webkit-line-clamp: none;}
.cases button, .cases button .caption-label {opacity: 1 !important; border-color: transparent !important; box-shadow: none !important;}
.cases button[data-shown] {outline: 3px solid #3b82f6;} .cases button[data-shown] .caption-label {background: #1d4ed8; color: #fff;}
.icon-wrap {display: none !important;}
.cases button:focus-visible {outline: 3px solid var(--color-accent); outline-offset: 2px;}

.cards {display: grid; grid-template-columns: repeat(auto-fit, minmax(150px, 1fr)); gap: 10px;}
.card {border: 1px solid var(--border-color-primary); border-radius: 10px; padding: 8px 12px;
  background: var(--block-background-fill); border-top: 5px solid #888;}
.card.blue {border-top-color: #0072b2;} .card.orange {border-top-color: #d55e00;}
.card.green {border-top-color: #009e73;} .card.purple {border-top-color: #cc79a7;}
.card-t {font-size: .84rem; opacity: .85;} .card-v {font-size: 1.45rem; font-weight: 700; line-height: 1.25;}
.card-s {font-size: .8rem; opacity: .85; line-height: 1.3;}
.legend {display: flex; flex-wrap: wrap; gap: 4px 18px; font-size: .92rem;}
.legend i {display: inline-block; width: 14px; height: 14px; border-radius: 3px; margin-right: 6px;
  vertical-align: -2px; border: 1px solid #8888;}
.map {max-width: 600px !important; margin: 0 auto; width: 100%;}
.placeholder {display: grid; place-items: center; text-align: center; min-height: 420px; padding: 24px;
  border: 2px dashed var(--border-color-primary); border-radius: 12px; font-size: 1.05rem;}
.err {border-left: 5px solid #b00020; padding: 10px 14px; border-radius: 4px; font-weight: 600;
  background: color-mix(in srgb, #b00020 14%, transparent);}
.note {margin-top: 10px; border-left: 5px solid #d55e00; padding: 8px 12px; border-radius: 4px; font-size: .92rem;
  background: color-mix(in srgb, #d55e00 12%, transparent);}
.prose table, .prose th, .prose td {border-color: var(--border-color-primary) !important;}
#run-btn {font-size: 1.1rem; min-height: 50px;}

.bars {display: grid; grid-template-columns: minmax(130px, max-content) 1fr; gap: 6px 14px; align-items: center;
  margin: 8px 0 20px;}
.bars .b {display: flex; align-items: center; gap: 8px;} .bars .b i {display: block; height: 20px; border-radius: 4px;}
.bars .b b {font-variant-numeric: tabular-nums;}
.flow {display: flex; flex-wrap: wrap; align-items: stretch; gap: 8px; margin: 6px 0 16px;}
.flow .n {flex: 1 1 150px; border: 1px solid var(--border-color-primary); border-top: 5px solid #0072b2;
  border-radius: 10px; padding: 8px 12px; background: var(--block-background-fill); font-size: .92rem;}
.flow .n.opt {border-top-color: #e69f00;} .flow .n.out {border-top-color: #009e73;} .flow .n b {display: block;}
.flow .a {align-self: center; font-size: 1.4rem; opacity: .7;}
@media (max-width: 700px) {.flow .a {display: none;} .flow .n {flex-basis: 100%;} #hero h1 {font-size: 1.4rem;}}
"""


def _load(name: str, default):
    p = MODEL_DIR / name
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else default


CARD = _load("card.json", {})
FLOODS = _load("case_studies.json", [])


def _get(*keys, default=None):
    d = CARD
    for k in keys:
        d = d.get(k, {}) if isinstance(d, dict) else {}
    return d if isinstance(d, (int, float)) else default


def num(v: float | None, spec: str = ".2f") -> str:
    return format(v, spec) if v is not None else "n/a"


def pct(v: float | None) -> str:
    return f"{100 * v:.0f} %" if v is not None else "n/a"


HERO = f"""<div id="hero"><div><h1>🛰️ Flood Mapper</h1>
<p>Finds flood water in <b>Sentinel-1 radar</b> images, which see through cloud and at night. Add a <b>Sentinel-2 photo</b>
of the flood and the app uses it wherever the sky was clear.</p>
<p class="by">By <a href="https://huggingface.co/AdithyaSNair" target="_blank">Adithya S Nair</a> and <a href="https://huggingface.co/Athulg" target="_blank">Athul Gireesh</a></p></div>
<div class="badges"><span>New floods, radar + photo: {num(_get("final_floods", "both", "iou"))} IoU</span>
<span>Radar only: {num(_get("final_floods", "radar", "iou"))} IoU</span><span>runs on any CPU</span></div></div>"""

WARNING = f"<div class='warnbar'><b>{DISCLAIMER}</b> Do not use these maps for safety decisions.</div>"

PLACEHOLDER = ("<div class='placeholder'><div>🗺️<br><b>Your flood map will appear here.</b><br>Choose a file and press "
               "<b>Map water</b>, or click an example.</div></div>")


def error_box(msg: str) -> str:
    return f"<div class='placeholder' style='min-height:0'><div class='err'>⚠️ {html.escape(msg)}</div></div>"


def _bars(rows: list[tuple[str, float | None, str]]) -> str:
    """Horizontal bars on a fixed 0-1 scale; the number is always printed beside the bar."""
    out = ""
    for name, v, colour in rows:
        bar = f"<i style='width:{80 * v:.1f}%;background:{colour}'></i>" if v is not None else ""
        out += f"<div>{html.escape(name)}</div><div class='b'>{bar}<b>{num(v)}</b></div>"
    return f"<div class='bars'>{out}</div>"


def accuracy_html() -> str:
    green, blue, orange, grey = "#009e73", "#0072b2", "#e69f00", "#8a8a8a"

    def group(split: str) -> str:
        return _bars([("This app, radar + photo", _get("metrics_photo", split, "water_iou"), green),
                      ("This app, radar only", _get("metrics", split, "water_iou"), blue),
                      ("Large optical teacher", _get("teacher", split, "water_iou"), orange)])
    f = "final_floods"
    return f"""<h2>How accurate is it?</h2>
<p>Every bar below is <b>IoU</b>: the overlap between the model's water and the true water, divided by everything
either of them calls water. 1 is a perfect map, 0 is no overlap. It is much stricter than "pixels correct".</p>
<h3>{len(FLOODS)} new floods, 2022 to 2025 (30 × 30 km each)</h3>
{_bars([("This app, radar + photo", _get(f, "both", "iou"), green), ("This app, radar only", _get(f, "radar", "iou"), blue),
        ("Large optical teacher", _get(f, "teacher", "iou"), orange), ("Simple radar rule", _get(f, "threshold", "iou"), grey)])}
<p>No model was trained or chosen with these floods; they were scored once. Pixels correct:
<b>{pct(_get(f, "both", "accuracy"))}</b> with a photo, <b>{pct(_get(f, "radar", "accuracy"))}</b> with radar only. The true
water here is a <b>water index of the same photo</b>, on cloud-free pixels, so this comparison favours everything that sees
the photo. The next two groups were labelled by experts, who also worked from photos but corrected them by hand.</p>
<h3>Test images checked by experts (90 images, Sen1Floods11)</h3>
{group("test")}
<h3>Bolivia, a flood event kept out of training (15 images)</h3>
{group("bolivia")}
<p>The <b>large optical teacher</b> is 45 times larger and needs a clear sky. The <b>simple radar rule</b> calls every pixel
darker than −18 dB water. Results differ a lot from flood to flood: water that is rough, shallow or under plants is often
missed. <b>Under full cloud the photo cannot help</b>, and the radar-only score applies.</p>"""


def accuracy_md() -> str:
    b, m, t = (CARD.get(k, {}).get("test", {}) for k in ("metrics_photo", "metrics", "teacher"))
    lines = ["### Other scores on the 90 expert-checked images", "", "| | Radar + photo | Radar only | Large optical teacher |",
             "|---|---|---|---|",
             f"| F1 (a gentler overlap score) | {num(b.get('f1'))} | {num(m.get('f1'))} | {num(t.get('f1'))} |",
             f"| Pixels correct (high because most land is easy) | {pct(b.get('accuracy'))} | {pct(m.get('accuracy'))} | "
             f"{pct(t.get('accuracy'))} |",
             f"| Average confidence error (ECE, lower is better) | {num(b.get('ece'), '.3f')} | {num(m.get('ece'), '.3f')} | |", ""]
    if FLOODS:
        lines += ["### New floods, one by one", "",
                  "| Flood | Landscape | IoU, radar + photo | IoU, radar only | Pixels correct, radar + photo |", "|---|---|---|---|---|"]
        lines += [f"| {r['place']}, {r['date']} | {r['landscape']} | {num(r['both'])} | {num(r['radar'])} | "
                  f"{pct(r['both_accuracy'])} |" for r in FLOODS]
        lines.append("")
    if CARD.get("false_water_pct"):
        lines += ["### Where it fails", "",
                  "These places had **no flood**. The numbers show how much dry land the app wrongly calls water.", "",
                  "| Place | Radar only | Radar + photo |", "|---|---|---|"]
        lines += [f"| {p} | {v['radar']:.1f} % | " + ("–" if v["both"] is None else f"{v['both']:.1f} %") + " |"
                  for p, v in CARD["false_water_pct"].items()]
        lines += ["", "Dry sand and melting snow return as little radar signal as calm water. A clear photo solves the "
                  "deserts but not the snow. Without one, add a radar image of a normal day: look-alikes are there on both "
                  "days, so they do not count as new flooding.", ""]
    lines.append("All experiments and formulas: `docs/RESULTS.md` in the project repository.")
    return "\n".join(lines)


HOWTO_MD = """## How to use this app
### Quick look (no files needed)
1. Open **Examples** and click a place. The map appears after about a second.
2. Drag the line in the picture: the left side is the image, the right side is the flood map.
3. Use the buttons above the picture to change the left side, for example to the satellite photo or the chance of water.

### Map your own image
1. Open **Your image**.
2. **Box 1, needed:** the radar image of the flood day.
3. **Box 2, optional but recommended:** a satellite photo of the same place, taken within about three days. The map is much
   better where the sky was clear.
4. **Box 3, optional:** a radar image of a normal day. It shows which water is new.
5. Press **Map water** and wait. On the website this takes about 15 to 20 seconds.
6. Open **Numbers and downloads** under the map to save the files.

No image yet? Click a place under the boxes to load its files, then press **Map water**. For many radar images, use
**Many images at once** at the bottom of that page.

Ordinary pictures (JPG, PNG, phone or drone photos) do not work. The app needs satellite files (GeoTIFF, 512 × 512
pixels). **About** shows how to get them for free.

### Read the result
| You see | It means |
|---|---|
| Blue | water |
| Orange | new flooding: water now, dry on the normal day |
| Purple | the model is unsure, check this part yourself |
| Water found | share and size of the area under water |
| Photo used on | how much of the map comes from the photo; the rest comes from radar |

**Too little or too much water?** Open **Adjust the map**. A lower *Water from probability* finds more water but also gives
more false alarms.

### Be careful with
- **Deserts and snow:** radar mistakes them for water. A clear photo fixes deserts, but not snow.
- **Radar only:** often misses water that is rough, shallow or under plants.
- **Decisions:** this is a research prototype. Do not use it for safety decisions.

### If something goes wrong
- **The page is slow to open:** the app sleeps when nobody uses it. Wait about a minute.
- **"This result has expired":** results are kept for 30 minutes. Map the image again.
- **An error under the button:** it says what is wrong with the file, such as the number of bands or the size.
"""

ABOUT_HTML = """<h2>How it works</h2>
<h4>Training: the large optical model teaches the small radar model</h4>
<div class="flow">
<div class="n opt"><b>Optical image</b>Sentinel-2, clear day</div><div class="a">→</div>
<div class="n opt"><b>Teacher</b>Prithvi-EO-2.0 (IBM / NASA), 300 million parameters</div><div class="a">→</div>
<div class="n opt"><b>Soft water map</b>a water probability for every pixel</div><div class="a">→</div>
<div class="n"><b>Student</b>MobileNetV3 U-Net, 6.7 million parameters. Sees only radar; learns from the teacher and from
expert labels</div></div>
<p>A second student of the same size sees the photo instead of the radar and learns from the same teacher.</p>
<h4>In this app, on a normal processor</h4>
<div class="flow">
<div class="n"><b>Radar image</b>Sentinel-1, VV and VH. Always needed</div><div class="a">+</div>
<div class="n opt"><b>Photo, optional</b>Sentinel-2 with its cloud classes</div><div class="a">→</div>
<div class="n"><b>Two small students</b>Photo model (13 MB) where the photo is clear, radar model (6.9 MB) everywhere else</div><div class="a">→</div>
<div class="n out"><b>Water probability</b>0 to 100 % for every pixel. Close to 0 or 100 % it is usually right; values in between only mean "unsure"</div>
<div class="a">→</div><div class="n out"><b>Map + confidence</b>GeoTIFF, picture and numbers</div></div>"""

ABOUT_MD = f"""
- **Why radar?** Floods come with clouds, and optical satellites see only the cloud. Radar works day and night in any
  weather, but it is harder to read.
- **What does purple mean?** The network is run 20 times with small random changes (MC dropout) and the answers are
  averaged. Pixels where the averaged answer is less than 80 % confident are painted purple. You can move that limit
  under *Adjust the map*. Where a clear photo was used, purple follows the photo model's own confidence instead.
- **What happens to my file?** It is checked, read as an image only, and deleted as soon as the map is made. The result
  stays in memory for 30 minutes so the sliders work, and download files are deleted automatically.

## Get your own images
### Radar (needed)
**Format:** GeoTIFF, 2 bands, 32-bit float, **VV then VH in dB**, 10 m pixels, 512 × 512 pixels (about 5 × 5 km). Any
size works with the command-line tool: `python app/cli.py scene.tif --out out/`.

**Google Earth Engine** (same processing as the training data):
```javascript
// change to your place (longitude, latitude), your dates and the UTM zone (EPSG code) of your place
var aoi = ee.Geometry.Point([-51.2, -30.0]).buffer(2600).bounds();
var s1 = ee.ImageCollection('COPERNICUS/S1_GRD').filterBounds(aoi).filterDate('2024-05-10', '2024-05-12')
  .filter(ee.Filter.listContains('transmitterReceiverPolarisation', 'VH')).select(['VV', 'VH']).first();
Export.image.toDrive({{image: s1.toFloat(), region: aoi, crs: 'EPSG:32722', dimensions: '512x512'}});
```
**Microsoft Planetary Computer** (no account needed): collection `sentinel-1-rtc`. Convert linear γ⁰ to dB with
`10·log10(γ⁰ · cos 37°)`; `scripts/24_external_case_study.py` does this for you.

### Satellite photo (optional)
A Sentinel-2 **L2A** GeoTIFF of the **same 512 × 512 pixels**, 7 bands in this order: **B02, B03, B04, B8A, B11, B12, SCL**.
Bands 1 to 6 are reflectance × 10000; SCL is the class band that marks clouds and snow. Use a date within about three days of the
radar image, because water moves. In Earth Engine, with the `aoi` from above:
```javascript
var s2 = ee.ImageCollection('COPERNICUS/S2_SR_HARMONIZED').filterBounds(aoi).filterDate('2024-05-08', '2024-05-09')
  .select(['B2', 'B3', 'B4', 'B8A', 'B11', 'B12', 'SCL']).mosaic();
Export.image.toDrive({{image: s2.toUint16(), region: aoi, crs: 'EPSG:32722', dimensions: '512x512'}});
```

## Credits
Made by [Adithya S Nair](https://huggingface.co/AdithyaSNair) and [Athul Gireesh](https://huggingface.co/Athulg), M.Tech Deep Learning project.

Data: Sen1Floods11 (Bonafilia et al., CVPR-W 2020, CC BY 4.0); new-flood and look-alike images from Microsoft Planetary
Computer (Sentinel-1 RTC, Sentinel-2 L2A). Contains modified Copernicus Sentinel data. Teacher: Prithvi-EO-2.0 (Apache-2.0). Code: MIT.

**{DISCLAIMER}**"""
