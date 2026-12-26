"""Gradio app: Sentinel-1 SAR -> flood water map, change map and calibrated uncertainty (INT8 ONNX, CPU).

    python app/demo.py                                   # http://127.0.0.1:7860
    PORT=7860 HOST=0.0.0.0 python app/demo.py            # container
    python app.py   (inside app/)                        # Hugging Face Space (the app/ folder is the Space)
    FLOOD_MAX_SIDE=8192 FLOOD_MAX_MB=600 python app/demo.py   # local use: enables large scenes

Security (spec 19.3): chips are .tif/.tiff <= 20 MB with 2 float32 bands of 512x512; large scenes are off unless
FLOOD_MAX_SIDE > 512 is set (local use) and then have their own size caps. Files are read as raster data only and
uploads are deleted right after use; requests are queued with a concurrency limit.
"""
from __future__ import annotations

import os
from dataclasses import dataclass

import gradio as gr
import matplotlib
from PIL import Image

matplotlib.use("Agg")

import pages  # noqa: E402
from cases import CASES, GROUPS, SAMPLES, Case  # noqa: E402
from floodmap import UNSURE_BELOW, FloodMapper, InputError  # noqa: E402
from ui_core import analyse_chip, drop, infer_chip, map_batch, map_large, render  # noqa: E402

MAPPER = FloodMapper(threads=int(os.environ.get("FLOOD_THREADS", 0)) or None)
UPLOAD_MAPPER = MAPPER
if os.environ.get("SPACES_ZERO_GPU"):  # Hugging Face ZeroGPU Space: uploads use the GPU, the examples do not need it
    import zerogpu

    UPLOAD_MAPPER = zerogpu.with_gpu(MAPPER)
MAX_SIDE = int(os.environ.get("FLOOD_MAX_SIDE", 512))
MAX_MB = float(os.environ.get("FLOOD_MAX_MB", 200))
LIVE = [c for c in CASES if c.path.exists()]
KEEP_S = 1800  # how long a result stays in memory for the sliders


# --------------------------------------------------------------------------- result panel (shared by both tabs)
@dataclass
class Panel:
    """Components that show one result, and the state behind them ({"scene": ..., "views": ..., "overlay": ...})."""
    cards: gr.HTML
    view: gr.Radio
    slider: gr.ImageSlider
    legend: gr.HTML
    thr: gr.Slider
    conf: gr.Slider
    md: gr.Markdown
    files: gr.File
    state: gr.State

    @property
    def outputs(self) -> list:
        return [self.cards, self.view, self.slider, self.legend, self.md, self.files, self.state]


def build_panel() -> Panel:
    cards = gr.HTML(padding=False)
    view = gr.Radio(["Radar image"], value="Radar image", label="Compare the flood map (right side) with")
    slider = gr.ImageSlider(show_label=False, max_height=640, buttons=["fullscreen"], elem_classes="map")
    legend = gr.HTML(padding=False)
    with gr.Accordion("Adjust the map", open=False):
        with gr.Row():
            thr = gr.Slider(0.1, 0.9, value=0.5, step=0.05, label="Water from probability",
                            info="Lower finds more water but makes more false alarms.")
            conf = gr.Slider(0.55, 0.95, value=UNSURE_BELOW, step=0.05, label="Unsure below confidence",
                             info="Higher paints more of the map purple.")
    with gr.Accordion("Numbers and downloads", open=False):
        md = gr.Markdown()
        files = gr.File(label="Map for GIS (GeoTIFF: water, probability, uncertainty), picture (PNG), report (JSON)",
                        file_count="multiple", interactive=False)
    p = Panel(cards, view, slider, legend, thr, conf, md, files, gr.State(None, time_to_live=KEEP_S))
    view.input(switch_view, [view, p.state], slider, show_progress="hidden")
    for s in (thr, conf):
        s.release(redraw, [p.state, thr, conf, view], p.outputs, show_progress="minimal", concurrency_limit=4)
    return p


def panel_values(scene: dict, thr: float, conf: float, view: str | None = None) -> tuple:
    r = render(scene, float(thr), float(conf))
    view = view if view in r["views"] else "Radar image"
    return (r["cards"], gr.Radio(choices=list(r["views"]), value=view), (r["views"][view], r["overlay"]), r["legend"],
            r["md"], r["files"], {"scene": scene, "views": r["views"], "overlay": r["overlay"]})


def switch_view(view: str, state: dict | None):
    if not state:
        raise gr.Error("This result has expired. Map the image again.")
    return state["views"][view], state["overlay"]


def redraw(state: dict | None, thr: float, conf: float, view: str):
    if not state:
        raise gr.Error("This result has expired. Map the image again.")
    return panel_values(state["scene"], thr, conf, view)


# --------------------------------------------------------------------------- examples tab
def thumbnails(kind: str) -> list[tuple[Image.Image, str]]:
    """Radar + coloured water previews of one example group, computed once at start-up."""
    out = []
    for c in (c for c in LIVE if c.kind == kind):
        r = analyse_chip(MAPPER, str(c.path), str(c.before) if c.before else None, mc=0, files=False,
                         optical=str(c.optical) if c.optical else None)
        out.append((Image.fromarray(r["overlay"]).resize((256, 256), Image.LANCZOS), c.caption))
    return out


def show_case(c: Case, thr: float = 0.5, conf: float = UNSURE_BELOW) -> tuple:
    scene = infer_chip(MAPPER, str(c.path), str(c.before) if c.before else None, c.file,
                       str(c.label) if c.label else None, optical=str(c.optical) if c.optical else None)
    return (f"## {c.title}\n{c.story} {c.look_for}", *panel_values(scene, thr, conf))


def picker(kind: str):
    """Click handler of one gallery (there is one gallery per example group)."""
    members = [c for c in LIVE if c.kind == kind]

    def pick(thr: float, conf: float, evt: gr.SelectData):
        return show_case(members[evt.index], thr, conf)
    return pick


# --------------------------------------------------------------------------- upload tab
def run_upload(upload: str | None, before: str | None, optical: str | None, thr: float, conf: float):
    """Map an uploaded chip. Problems are written on the page, not in a pop-up that disappears."""
    def fail(msg: str) -> tuple:
        return (gr.HTML(value=pages.error_box(msg), visible=True), gr.Column(visible=False), None, None, None,
                *[gr.skip()] * 7)

    if not upload:
        return fail("Choose a flood-day radar image first (box 1), or click one of the examples.")
    if any(p and not os.path.exists(p) for p in (upload, before, optical)):
        return fail("Files are deleted right after mapping. Please add the file again.")
    try:
        scene = infer_chip(UPLOAD_MAPPER, upload, before, optical=optical)
    except InputError as e:
        return fail(str(e))
    except OSError:
        return fail("The file could not be read as a GeoTIFF.")
    finally:
        for p in (upload, before, optical):
            drop(p)
    # the uploads are gone: empty the boxes so the page does not show files that no longer exist
    return gr.HTML(visible=False), gr.Column(visible=True), None, None, None, *panel_values(scene, thr, conf)


def run_batch(files: list[str] | None):
    if not files:
        raise gr.Error("Add one or more 512 × 512 Sentinel-1 images first.")
    try:
        head, rows, z = map_batch(MAPPER, list(files))
    except InputError as e:
        for f in files:
            drop(f)
        raise gr.Error(str(e)) from None
    return gr.Dataframe(value=rows, headers=head, visible=True), gr.File(value=z, visible=True), None


def run_large(upload: str | None):
    if not upload:
        raise gr.Error("Add a Sentinel-1 GeoTIFF (VV, VH in dB) first.")
    try:
        return map_large(MAPPER, upload, 20, MAX_MB, MAX_SIDE)
    except InputError as e:
        raise gr.Error(str(e)) from None
    finally:
        drop(upload)


# --------------------------------------------------------------------------- page
TIF: dict = {"file_types": [".tif", ".tiff"], "type": "filepath"}
# one highlight for all galleries: each gallery only knows about its own pictures
MARK_SHOWN = """() => {
  const mark = b => { document.querySelectorAll('.cases button[data-shown]').forEach(x => x.removeAttribute('data-shown'));
                      if (b) b.setAttribute('data-shown', ''); };
  document.addEventListener('click', e => { const b = e.target.closest('.cases button'); if (b) mark(b); });
  setTimeout(() => mark(document.querySelector('.cases button')), 300);
}"""
# bring the top of the new result into view when it is above or far below the visible part of the page
SCROLL = """() => { const e = document.querySelector('%s'), t = e.getBoundingClientRect().top;
  if (t < 0 || t > innerHeight * 0.6) e.scrollIntoView({behavior: 'smooth'}); }"""

with gr.Blocks(title="Flood Mapper · radar and satellite photos", delete_cache=(1800, 3600)) as demo:
    gr.HTML(pages.HERO, padding=False)
    gr.HTML(pages.WARNING, padding=False)

    with gr.Tab("Examples"):
        with gr.Row(equal_height=False):
            with gr.Column(scale=4, min_width=300, elem_id="ex-list"):
                gals = {}
                for kind, title, text in GROUPS:
                    thumbs = thumbnails(kind)
                    if thumbs:
                        gr.HTML(f"<div class='group-title'>{title}<br><small>{text}</small></div>", padding=False)
                        gals[kind] = gr.Gallery(value=thumbs, columns=3, fit_columns=False, height="auto",
                                                allow_preview=False, show_label=False, label=title,
                                                container=False, buttons=[], elem_classes="cases")
            with gr.Column(scale=7, min_width=320, elem_id="ex-result"):
                headline = gr.Markdown()
                ex = build_panel()
        for kind, g in gals.items():
            g.select(picker(kind), [ex.thr, ex.conf], [headline, *ex.outputs], concurrency_limit=2
                     ).then(None, js=SCROLL % "#ex-result")
        if LIVE:
            demo.load(lambda: show_case(LIVE[0]), None, [headline, *ex.outputs], js=MARK_SHOWN)

    with gr.Tab("Your image"):
        with gr.Row(equal_height=False):
            with gr.Column(scale=4, min_width=300):
                gr.Markdown("**Sentinel-1 GeoTIFF**, 512 × 512 pixels, 2 bands (VV, VH) in dB, up to 20 MB. "
                            "**A Sentinel-2 photo makes the map much better** where the sky was clear: same pixels, 7 "
                            "bands. A normal-day radar image shows what is newly flooded. *About* explains how to get "
                            "them.")
                up = gr.File(label="1 · Flood-day radar image", **TIF, height=130)
                photo = gr.File(label="2 · Satellite photo (optional)", **TIF, height=130)
                before = gr.File(label="3 · Normal-day radar (optional)", **TIF, height=130)
                btn = gr.Button("Map water", variant="primary", elem_id="run-btn")
                shown = [c for k, n in (("photo", 2), ("flood", 2), ("benchmark", 1))
                         for c in [c for c in LIVE if c.kind == k][:n]]
                if shown:
                    gr.Examples([[str(p) if p else None for p in (c.path, c.before, c.optical)] for c in shown], [up, before, photo],
                                example_labels=[c.title.split(":")[0] for c in shown],
                                label="No file? Click a place to load it, then press Map water")
                    with gr.Accordion("Download the example files", open=False):
                        gr.File(value=sorted(str(p) for p in SAMPLES.glob("*.tif")), show_label=False,
                                file_count="multiple", interactive=False)
            with gr.Column(scale=7, min_width=320, elem_id="up-result"):
                note = gr.HTML(pages.PLACEHOLDER, padding=False)
                with gr.Column(visible=False) as box:
                    mine = build_panel()
        btn.click(run_upload, [up, before, photo, mine.thr, mine.conf], [note, box, up, before, photo, *mine.outputs],
                  concurrency_limit=2).then(None, js=SCROLL % "#up-result")
        with gr.Accordion("Many images at once (up to 20)", open=False):
            files = gr.File(label="Sentinel-1 images", file_count="multiple", **TIF, height=160)
            bbtn = gr.Button("Map all", variant="primary")
            btab = gr.Dataframe(label="Results", interactive=False, visible=False)
            bzip = gr.File(label="All maps and a summary table (zip)", visible=False)
            bbtn.click(run_batch, files, [btab, bzip, files], concurrency_limit=1)
        if MAX_SIDE > 512:
            with gr.Accordion(f"Large scene (up to {MAX_SIDE} pixels per side, {MAX_MB:.0f} MB)", open=False):
                with gr.Row(equal_height=False):
                    with gr.Column(scale=4, min_width=300):
                        lup = gr.File(label="Sentinel-1 scene (VV, VH in dB)", **TIF, height=130)
                        lbtn = gr.Button("Map scene", variant="primary")
                        lstats = gr.Markdown()
                        ldl = gr.File(label="Flood map (GeoTIFF, full resolution)")
                    with gr.Column(scale=7, min_width=320):
                        l_ovl = gr.Image(label="Water (blue) on the radar image", height=420)
                        with gr.Row():
                            l_prob = gr.Image(label="Chance of water (yellow = likely)", height=280)
                            l_unc = gr.Image(label="Uncertainty (bright = unsure)", height=280)
                lbtn.click(run_large, lup, [l_ovl, l_prob, l_unc, lstats, ldl], concurrency_limit=1)

    with gr.Tab("How to use"):
        gr.Markdown(pages.HOWTO_MD)
    with gr.Tab("Accuracy"):
        gr.HTML(pages.accuracy_html(), padding=False)
        gr.Markdown(pages.accuracy_md())
    with gr.Tab("About"):
        gr.HTML(pages.ABOUT_HTML, padding=False)
        gr.Markdown(pages.ABOUT_MD)

FONT = ["system-ui", "Segoe UI", "Roboto", "Helvetica", "Arial", "sans-serif"]  # local fonts only: works offline
THEME = gr.themes.Soft(primary_hue="blue", neutral_hue="slate", text_size=gr.themes.sizes.text_md, font=FONT,
                       font_mono=["ui-monospace", "Consolas", "monospace"])


def launch() -> None:
    """Start the server. Honours HOST/PORT, Gradio's own GRADIO_SERVER_* variables and Hugging Face Spaces."""
    host = os.environ.get("HOST") or os.environ.get("GRADIO_SERVER_NAME") or (
        "0.0.0.0" if os.environ.get("SPACE_ID") else "127.0.0.1")
    port = int(os.environ.get("PORT") or os.environ.get("GRADIO_SERVER_PORT") or 7860)
    demo.queue(max_size=16, default_concurrency_limit=2).launch(
        theme=THEME, css=pages.CSS, server_name=host, server_port=port,
        share=os.environ.get("GRADIO_SHARE", "0") == "1",  # temporary public link (Kaggle / remote notebooks)
        inbrowser=os.environ.get("FLOOD_OPEN_BROWSER", "0") == "1",  # opens the page once the server is ready
        show_error=True)


if __name__ == "__main__":
    launch()
