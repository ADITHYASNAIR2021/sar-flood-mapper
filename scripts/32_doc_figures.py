"""Figures for docs/PROJECT_DOCUMENTATION.md: block diagrams drawn with matplotlib plus charts read from the
results tables (no new training or inference; every number comes from results/tables or runs/).

    python scripts/32_doc_figures.py          -> docs/figures/*.png
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
TAB, OUT = ROOT / "results" / "tables", ROOT / "docs" / "figures"
C = {"data": "#dbeafe", "teacher": "#fde68a", "student": "#bbf7d0", "deploy": "#e9d5ff", "loss": "#fecaca",
     "grey": "#e5e7eb", "edge": "#374151", "blue": "#2563eb", "orange": "#ea580c", "green": "#16a34a",
     "purple": "#7c3aed", "red": "#dc2626"}
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "axes.spines.top": False,
                     "axes.spines.right": False, "savefig.dpi": 160, "savefig.bbox": "tight"})


# --------------------------------------------------------------------------- drawing helpers
def box(ax, x, y, w, h, text, color, fs=9, bold=False):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.08", fc=color,
                                ec=C["edge"], lw=1.1))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs, wrap=True,
            fontweight="bold" if bold else "normal")


def arrow(ax, p, q, text="", color=None, style="-|>", rad=0.0, fs=8):
    ax.add_patch(FancyArrowPatch(p, q, arrowstyle=style, mutation_scale=12, lw=1.2, color=color or C["edge"],
                                 connectionstyle=f"arc3,rad={rad}"))
    if text:
        ax.text((p[0] + q[0]) / 2, (p[1] + q[1]) / 2 + 0.12, text, ha="center", va="bottom", fontsize=fs,
                color=color or C["edge"], style="italic")


def canvas(w, h, title):
    fig, ax = plt.subplots(figsize=(w, h))
    ax.set_xlim(0, w)
    ax.set_ylim(0, h)
    ax.axis("off")
    ax.set_title(title, fontsize=13, fontweight="bold", loc="left")
    return fig, ax


def save(fig, name):
    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / f"{name}.png")
    plt.close(fig)
    print("wrote", name)


# --------------------------------------------------------------------------- block diagrams
def system_overview():
    fig, ax = canvas(15, 7.2, "System overview: train with an optical teacher, deploy a radar-only student")
    lanes = [(5.6, "1  Data", C["data"]), (4.15, "2  Teacher (optical, offline)", C["teacher"]),
             (2.7, "3  Student training (radar)", C["student"]), (1.25, "4  Compression + deployment", C["deploy"])]
    for y, name, col in lanes:
        ax.add_patch(FancyBboxPatch((0.1, y - 0.15), 14.8, 1.25, boxstyle="round,pad=0,rounding_size=0.1",
                                    fc=col, ec="none", alpha=0.35))
        ax.text(0.25, y + 0.95, name, fontsize=10, fontweight="bold", va="top")
    box(ax, 0.4, 5.6, 2.9, 0.75, "Sen1Floods11 hand-labelled\n446 chips (252/89/90 + 15 Bolivia)", "white", fs=8.5)
    box(ax, 3.7, 5.6, 2.9, 0.75, "Sen1Floods11 weak chips\n4,385 (3,993 leakage-free)", "white")
    box(ax, 7.0, 5.6, 2.6, 0.75, "Sentinel-1 radar\nVV, VH (dB), 10 m", "white")
    box(ax, 10.0, 5.6, 2.4, 0.75, "Sentinel-2 optical\n13 bands, same date", "white")
    box(ax, 12.7, 5.6, 2.0, 0.75, "External tests\n5 floods + 5 dry sites", "white")
    box(ax, 7.0, 4.15, 2.6, 0.75, "s2cloudless\ncloud probability", "white")
    box(ax, 10.0, 4.15, 2.4, 0.75, "Prithvi-EO-2.0-300M\n(Sen1Floods11 head)", "white", bold=True)
    box(ax, 12.7, 4.15, 2.0, 0.75, "Soft labels p_t,\nconfidence c_t, cloud", "white")
    box(ax, 0.4, 2.7, 3.0, 0.75, "Mixed batch: 8 hand crops\n+ 8 teacher-labelled crops", "white")
    box(ax, 3.8, 2.7, 3.2, 0.75, "MobileNetV3-Large U-Net\n6.69 M parameters (student)", "white", bold=True)
    box(ax, 7.4, 2.7, 3.4, 0.75, "Loss = Dice + Focal (hand)\n+ 2 x reliability-weighted KD (teacher)", "white")
    box(ax, 11.2, 2.7, 3.5, 0.75, "Select on validation; fit\ntemperature T (calibration)", "white")
    box(ax, 0.4, 1.25, 2.9, 0.75, "ONNX export\n(T folded in the graph)", "white")
    box(ax, 3.7, 1.25, 2.9, 0.75, "Static INT8 (QDQ)\n64 train chips calibrate", "white")
    box(ax, 7.0, 1.25, 2.6, 0.75, "MC-dropout head\n(uncertainty, 1 pass)", "white")
    box(ax, 10.0, 1.25, 2.4, 0.75, "Gradio app / CLI\nDocker / HF Space", "white", bold=True)
    box(ax, 12.7, 1.25, 2.0, 0.75, "Water map, km²,\nuncertainty, GeoTIFF", "white")
    arrow(ax, (11.2, 5.6), (8.3, 4.9))
    arrow(ax, (11.2, 5.6), (11.2, 4.9))
    arrow(ax, (8.3, 4.9), (13.4, 4.9), "cloud prob.", rad=-0.3)
    arrow(ax, (12.4, 4.52), (12.7, 4.52))
    arrow(ax, (5.15, 5.6), (1.9, 3.45), "radar crops")
    arrow(ax, (1.85, 5.6), (1.85, 3.45))
    arrow(ax, (13.7, 4.15), (9.1, 3.45), "targets + weights", rad=-0.15)
    for a, b in ((3.4, 3.8), (7.0, 7.4), (10.8, 11.2)):
        arrow(ax, (a, 3.07), (b, 3.07))
    ax.plot([12.95, 12.95, 1.85], [2.7, 2.47, 2.47], color=C["edge"], lw=1.2)
    arrow(ax, (1.85, 2.47), (1.85, 2.0))
    ax.text(7.4, 2.49, "best checkpoint", ha="center", va="bottom", fontsize=8, style="italic", color=C["edge"])
    for a, b in ((3.3, 3.7), (6.6, 7.0), (9.6, 10.0), (12.4, 12.7)):
        arrow(ax, (a, 1.62), (b, 1.62))
    ax.text(7.5, 0.55, "At inference only radar is needed: the optical teacher is used for training only, "
            "so the deployed model works through cloud and at night.", ha="center", fontsize=9.5, style="italic")
    save(fig, "fig01_system_overview")


def student_architecture():
    fig, ax = canvas(15, 8.2, "Student network: MobileNetV3-Large encoder + U-Net decoder (input 3 x 512 x 512)")
    enc = [("Input\nVV, VH, VV-VH", "3 x 512²"), ("Stage 1\nstem + IR", "16 x 256²"), ("Stage 2\ninverted res.", "24 x 128²"),
           ("Stage 3\nIR + SE", "40 x 64²"), ("Stage 4\nIR + SE", "112 x 32²"), ("Stage 5\nIR + SE", "960 x 16²")]
    dec = [("Dropout2d p=0.1 -> head\n3x3 conv -> logit / T", "1 x 512²"), ("Decoder 5", "16 x 512²"), ("Decoder 4", "32 x 256²"),
           ("Decoder 3", "64 x 128²"), ("Decoder 2", "128 x 64²"), ("Decoder 1", "256 x 32²")]
    ys = [6.0, 5.1, 4.2, 3.3, 2.4, 1.5]
    for i, ((n, s), y) in enumerate(zip(enc, ys)):
        w = 2.3 + 0.25 * i
        box(ax, 0.5, y, w, 0.7, f"{n}\n{s}", C["data"] if i == 0 else C["student"], fs=8.5)
        if i:
            arrow(ax, (1.4, ys[i - 1]), (1.4, y + 0.7))
    for i, ((n, s), y) in enumerate(zip(dec, ys)):
        w = 2.3 + 0.25 * i
        box(ax, 14.5 - w, y, w, 0.7, f"{n}\n{s}", C["deploy"] if i == 0 else C["teacher"], fs=8.5)
        if i:
            arrow(ax, (13.6, y + 0.7), (13.6, ys[i - 1]))
    for i in range(1, 5):  # skip connections: encoder stage i -> decoder block of same resolution
        y = ys[i] + 0.35
        arrow(ax, (0.5 + 2.3 + 0.25 * i, y), (14.5 - 2.3 - 0.25 * (i + 1) + 0.0, ys[i + 1] + 0.35 if i < 5 else y),
              "skip (concat)" if i == 2 else "", color=C["blue"], rad=0.0)
    arrow(ax, (0.5 + 2.3 + 0.25 * 5, ys[5] + 0.35), (14.5 - 2.3 - 0.25 * 5, ys[5] + 0.35), "bottleneck -> upsample x2",
          color=C["green"])
    ax.text(7.5, 0.7, "Dropout2d acts on the 16-channel decoder output: on during training and for MC-dropout "
            "uncertainty, off for the main prediction. T = temperature (calibration), folded into the exported graph.",
            ha="center", fontsize=8.5, style="italic", wrap=True)
    ax.text(7.5, 7.65, "Encoder 2.97 M params (ImageNet init)   ·   Decoder 3.71 M   ·   Head 145   ·   Total 6.69 M",
            ha="center", fontsize=9.5, fontweight="bold")
    ax.text(7.5, 7.25, "IR = inverted residual block (depthwise conv), SE = squeeze-and-excitation; each decoder block = "
            "upsample x2, concat skip, 2 x (3x3 conv + BN + ReLU)", ha="center", fontsize=8.5, style="italic")
    save(fig, "fig02_student_architecture")


def training_step():
    fig, ax = canvas(15, 6.2, "One training step: supervised loss on hand labels + reliability-weighted distillation")
    box(ax, 0.3, 4.4, 3.0, 0.9, "8 hand-labelled crops\n256 x 256, label y in {0,1,-1}", C["data"])
    box(ax, 0.3, 1.6, 3.0, 0.9, "8 teacher-labelled crops\n256 x 256, no human label", C["teacher"])
    box(ax, 3.9, 3.0, 2.7, 0.9, "F1 encoding\nVV, VH, VV-VH, ±1 dB jitter,\nflips / 90° rotations", C["grey"], fs=8.5)
    box(ax, 7.2, 3.0, 2.4, 0.9, "Student\nlogit z", C["student"], bold=True)
    box(ax, 10.3, 4.4, 4.3, 0.9, "L_sup = Dice(z, y) + Focal(z, y; α=0.75, γ=2)\nmasked: label -1 (no data) ignored", C["loss"], fs=8.5)
    box(ax, 10.3, 1.6, 4.3, 0.9, "L_KD = τ² · Σ w·BCE(z/τ, σ(logit p_t / τ)) / Σ w\nτ = 2,  w = c_t^γ · (1 − cloud) · s2_valid", C["loss"], fs=8.5)
    box(ax, 2.8, 0.2, 7.4, 0.75, "Teacher maps (pre-computed once): p_t water prob., c_t = |2 p_t − 1|, cloud prob.",
        C["teacher"], fs=8.5)
    box(ax, 11.2, 3.0, 2.5, 0.9, "L = L_sup + λ·L_KD\nλ = 2", "white", bold=True)
    arrow(ax, (3.3, 4.85), (3.9, 3.6))
    arrow(ax, (3.3, 2.05), (3.9, 3.3))
    arrow(ax, (6.6, 3.45), (7.2, 3.45))
    arrow(ax, (9.6, 3.6), (10.3, 4.85), "hand half")
    arrow(ax, (9.6, 3.3), (10.3, 2.05), "teacher half")
    arrow(ax, (6.8, 0.95), (10.3, 1.9), rad=-0.2)
    arrow(ax, (12.45, 4.4), (12.45, 3.9))
    arrow(ax, (12.45, 2.5), (12.45, 3.0))
    ax.text(7.5, 5.75, "AdamW (encoder 3e-4, decoder 1e-3, wd 1e-4) · 3 warm-up epochs + cosine · AMP · grad clip 1.0 · "
            "≤ 80 epochs, early stop on validation IoU (patience 15)", ha="center", fontsize=8.8, style="italic")
    save(fig, "fig03_training_step")


def inference_pipeline():
    fig, ax = canvas(15, 4.6, "Inference in the app (CPU only, about 0.2 s per 512 x 512 chip)")
    steps = [("Upload GeoTIFF\n2 bands, float32 dB,\n512 x 512, ≤ 20 MB", C["data"]),
             ("Validate + read\n(reject anything else;\nfile deleted after use)", C["grey"]),
             ("Encode\nclip p1..p99, z-score\nVV, VH, VV-VH", C["grey"]),
             ("INT8 student\n(ONNX Runtime)\nlogit / T", C["student"]),
             ("Water probability\n≥ 0.5 -> water", C["deploy"]),
             ("Area in km²\nfrom georeference", C["deploy"])]
    for i, (t, col) in enumerate(steps):
        box(ax, 0.3 + i * 2.45, 2.2, 2.15, 1.25, t, col, fs=8.5)
        if i:
            arrow(ax, (0.3 + i * 2.45 - 0.3, 2.82), (0.3 + i * 2.45, 2.82))
    box(ax, 4.6, 0.35, 5.5, 1.1, "INT8 features model (16 ch) -> head as 16 per-channel maps\n20 dropout masks summed -> "
        "mean prob -> entropy\n= uncertainty map (exact MC-dropout, one network pass)", C["loss"], fs=8.5)
    box(ax, 10.4, 0.35, 4.3, 1.1, "Outputs: overlay, probability, uncertainty,\nchange vs. normal-day image,"
        " PNG + 3-band\nGeoTIFF + JSON report", C["deploy"], fs=8.5)
    arrow(ax, (6.0, 2.2), (6.6, 1.45))
    arrow(ax, (10.1, 0.9), (10.4, 0.9))
    arrow(ax, (12.85, 2.2), (12.55, 1.45))
    save(fig, "fig04_inference_pipeline")


def repo_layout():
    fig, ax = canvas(15, 5.6, "Code organisation (bounded contexts)")
    groups = [(0.3, "configs/", "data.yaml, student_base.yaml\nexperiments/*.yaml (27 runs)\nexport.yaml", C["grey"]),
              (3.3, "src/floodkd/", "io, dataset, transforms, speckle\nmodels, losses, train_loop, semi\nmetrics, evaluation, "
               "uncertainty\nensemble, cloud, viz, utils", C["student"]),
              (6.3, "scripts/", "00-08 data + teacher\n09-11 train, evaluate, calibrate\n12-14 export, INT8, benchmark\n"
               "15-31 baselines, tables, studies\nrun_matrix.py (queue)", C["teacher"]),
              (9.3, "app/", "floodmap.py (ONNX core)\nui_core.py, demo.py, pages.py\ncases.py, tiling.py, cli.py\n"
               "model/, samples/", C["deploy"]),
              (12.3, "tests/ + docs/", "11 pytest modules (58 tests)\nRESULTS, DEVIATIONS, PLAN\nMODEL/DATA cards, ISSUES\n"
               "notebook (auto-built)", C["data"])]
    for x, name, body, col in groups:
        box(ax, x, 1.0, 2.6, 3.4, "", col)
        ax.text(x + 1.3, 4.05, name, ha="center", fontsize=11, fontweight="bold")
        ax.text(x + 1.3, 2.6, body, ha="center", va="center", fontsize=8.5)
    for a in (2.9, 5.9, 8.9, 11.9):
        arrow(ax, (a, 2.7), (a + 0.4, 2.7))
    ax.text(7.5, 0.45, "Configs drive scripts; scripts call the floodkd library; the app needs only numpy, "
            "ONNX Runtime and rasterio (no PyTorch).", ha="center", fontsize=9, style="italic")
    save(fig, "fig05_code_layout")


# --------------------------------------------------------------------------- charts
def dataset_chart():
    d = pd.read_csv(TAB / "t1_dataset.csv")
    d = d[d.split.isin(["train", "valid", "test", "bolivia"])]
    fig, (a, b) = plt.subplots(1, 2, figsize=(12, 4))
    cols = [C["green"], C["blue"], C["orange"], C["purple"]]
    a.bar(d.split, d.chips, color=cols)
    for x, v in zip(d.split, d.chips):
        a.text(x, v + 4, str(v), ha="center")
    a.set_title("Hand-labelled chips per split (512 x 512, 10 m)")
    a.set_ylabel("chips")
    b.bar(d.split, d.water_pct.astype(float), color=cols, label="water")
    b.bar(d.split, d.label_nodata_pct.astype(float), bottom=d.water_pct.astype(float), color=C["grey"], label="no-data")
    b.set_title("Share of pixels: water vs. no-data label")
    b.set_ylabel("% of pixels")
    b.legend(frameon=False)
    save(fig, "fig06_dataset")


def family_chart():
    f = pd.read_csv(TAB / "t13_families.csv")
    keep = [("Otsu_global", "Otsu threshold (global)"), ("SEGFORMER_B0", "SegFormer-B0"),
            ("TERRAMIND_TINY_S1", "TerraMind-tiny (SAR FM)"), ("NO_F3", "Student, no teacher"),
            ("UNET_R34_SUP", "U-Net ResNet-34"), ("FULL", "Student + teacher (1x)"),
            ("FULL_S4", "Student + teacher (4x steps)"), ("FULL_WEAK4K_S4", "+ 3,993 teacher chips (4x)"),
            ("TEACHER_S2", "Teacher (optical input)")]
    rows = []
    for fam, lab in keep:
        g = f[f.family == fam].set_index("split")
        if "test" in g.index:
            rows.append((lab, g.loc["test", "water_iou"], g.loc["test", "water_iou_std"],
                         g.loc["bolivia", "water_iou"] if "bolivia" in g.index else np.nan))
    lab, t, ts, bo = zip(*rows)
    y = np.arange(len(lab))
    fig, ax = plt.subplots(figsize=(11, 5.2))
    col = [C["red"] if l.startswith("Teacher") else C["green"] if l.startswith(("Student +", "+")) else
           C["blue"] if l.startswith("Student") else "#9ca3af" for l in lab]
    ax.barh(y - 0.2, t, 0.4, xerr=np.nan_to_num(ts), color=col, label="test (90 chips)")
    ax.barh(y + 0.2, bo, 0.4, color=col, alpha=0.45, label="Bolivia (unseen event)")
    for yi, v, s in zip(y, t, np.nan_to_num(ts)):
        ax.text(v + s + 0.006, yi - 0.2, f"{v:.3f}", va="center", fontsize=8.5)
    ax.set_yticks(y, lab)
    ax.set_xlim(0.4, 0.86)
    ax.set_xlabel("water IoU (mean of seeds)")
    ax.set_title("Accuracy on Sen1Floods11: baselines, student variants and the optical teacher")
    from matplotlib.patches import Patch
    ax.legend([Patch(color="#4b5563"), Patch(color="#4b5563", alpha=0.45)], ["test (90 chips, ± seed std)",
              "Bolivia (unseen event)"], frameon=False, loc="lower right")
    save(fig, "fig07_model_comparison")


def budget_chart():
    f = pd.read_csv(TAB / "t13_families.csv")
    fams = [("NO_F3", "no teacher\n1x"), ("NO_F3_S4", "no teacher\n4x"), ("FULL", "teacher 1K\n1x"),
            ("FULL_S4", "teacher 1K\n4x"), ("FULL_WEAK4K", "teacher 4K\n1x"), ("FULL_WEAK4K_S4", "teacher 4K\n4x"),
            ("FULL_WEAK4K_S8", "teacher 4K\n8x")]
    fig, ax = plt.subplots(figsize=(12, 4.6))
    x = np.arange(len(fams))
    for k, (split, col) in enumerate((("valid", C["blue"]), ("test", C["orange"]), ("bolivia", C["purple"]))):
        m = [f[(f.family == a) & (f.split == split)].water_iou.iloc[0] for a, _ in fams]
        s = [f[(f.family == a) & (f.split == split)].water_iou_std.iloc[0] for a, _ in fams]
        ax.bar(x + (k - 1) * 0.27, m, 0.27, yerr=s, color=col, label=split, capsize=2)
    ax.axhline(0.719, ls="--", color=C["red"], lw=1)
    ax.text(len(fams) - 0.5, 0.721, "Garg et al. 2023 test 0.719", color=C["red"], ha="right", fontsize=8.5)
    ax.set_xticks(x, [b for _, b in fams])
    ax.set_ylim(0.6, 0.76)
    ax.set_ylabel("water IoU (3 seeds)")
    ax.set_title("Training-budget study (D36): longer training only helps when the teacher is used")
    ax.legend(frameon=False, ncol=3)
    save(fig, "fig08_budget_study")


def label_efficiency_chart():
    d = pd.read_csv(TAB / "t7_label_efficiency.csv")
    n = d.iloc[:, 0].str.extract(r"(\d+) \((\d+)%\)").astype(int)
    pct = n[1].to_numpy()
    num = lambda c: d[c].str.split(" ± ").str[0].astype(float).to_numpy()  # noqa: E731
    fig, (a, b) = plt.subplots(1, 2, figsize=(12, 4))
    for ax, split in ((a, "test"), (b, "bolivia")):
        ax.plot(pct, num(f"NO_F3 {split}"), "o-", color=C["grey"], label="no teacher", lw=2)
        ax.plot(pct, num(f"FULL {split}"), "o-", color=C["green"], label="with teacher", lw=2)
        ax.set_xticks(pct, [f"{p} %" for p in pct])
        ax.set_xlabel("share of the 252 hand-labelled training chips")
        ax.set_ylabel("water IoU")
        ax.set_title(f"{split.capitalize()}: distillation matters most with few labels")
        ax.legend(frameon=False)
    save(fig, "fig09_label_efficiency")


def precision_chart():
    d = pd.read_csv(TAB / "t10_precision.csv")
    fig, (a, b) = plt.subplots(1, 2, figsize=(12, 4))
    a.bar(d.precision, d.file_mb, color=[C["green"] if "INT8" in p else C["grey"] for p in d.precision])
    a.set_ylabel("model file (MB)")
    a.set_title("Model size by numeric precision")
    a.tick_params(axis="x", rotation=20)
    for s, col in (("valid", C["blue"]), ("test", C["orange"]), ("bolivia", C["purple"])):
        b.plot(d.precision, d[f"{s}_iou"], "o-", color=col, label=s)
    b.set_ylabel("water IoU")
    b.set_title(f"Accuracy by precision (run {d.run.iloc[0]})")
    b.tick_params(axis="x", rotation=20)
    b.legend(frameon=False)
    save(fig, "fig10_precision")


def curves_chart():
    # the documentation describes the first app model (D37); a small notebook run may not have trained it
    run = next(r for r in ("FULL_WEAK4K_S8_seed0", "FULL_seed0") if (ROOT / "runs" / r / "metrics.csv").exists())
    m = pd.read_csv(ROOT / "runs" / run / "metrics.csv")
    fig, (a, b) = plt.subplots(1, 2, figsize=(12, 4))
    for c, col in (("loss", C["blue"]), ("loss_sup", C["orange"]), ("loss_kd", C["green"])):
        if c in m:
            a.plot(m.epoch, m[c], color=col, label=c)
    a.set_xlabel("epoch")
    a.set_ylabel("loss")
    a.set_title(f"Training losses ({run})")
    a.legend(frameon=False)
    vcol = next(c for c in ("val_water_iou", "val_iou", "valid_water_iou") if c in m)
    b.plot(m.epoch, m[vcol], color=C["purple"])
    best = m[vcol].idxmax()
    b.scatter([m.epoch[best]], [m[vcol][best]], color=C["red"], zorder=3)
    b.annotate(f"best {m[vcol][best]:.3f} @ epoch {int(m.epoch[best])}", (m.epoch[best], m[vcol][best]),
               xytext=(m.epoch[best], 0.665), ha="center", arrowprops={"arrowstyle": "-", "color": C["red"]})
    b.set_xlabel("epoch")
    b.set_ylabel("validation water IoU")
    b.set_title("Model selection on validation only")
    save(fig, "fig11_training_curves")


def external_chart():
    d = pd.read_csv(TAB / "t9_external.csv").dropna(subset=["student_iou"])
    ev = "event"
    names = {"student_iou": "student (radar, INT8)", "teacher_iou": "teacher (optical)", "vv_threshold_iou": "VV threshold"}
    cols = [c for c in names if c in d]
    d = d.sort_values("student_iou", ascending=False)
    fig, ax = plt.subplots(figsize=(14, 4.8))
    x = np.arange(len(d))
    pal = ["#0072b2", "#e69f00", "#8a8a8a"]  # as in the app: student, teacher, threshold
    for k, c in enumerate(cols):
        ax.bar(x + (k - (len(cols) - 1) / 2) * 0.25, d[c], 0.25, label=names[c], color=pal[k % 4])
    ax.set_xticks(x, [e.rsplit("_", 1)[0].replace("_", " ") + "\n" + e[-4:] for e in d[ev]], rotation=30, fontsize=8.5)
    ax.set_ylabel("IoU vs Sentinel-2 reference")
    ax.set_title("16 unseen floods, 2021–2026 (radar from Planetary Computer, never used in training)")
    ax.set_ylim(0, 1.15)
    ax.legend(frameon=False, fontsize=8.5, ncol=3, loc="upper center")
    save(fig, "fig12_external_floods")


def final_floods_chart():
    """18 floods scored once (D46): one row per flood, radar only against radar + photo."""
    if not (TAB / "t20_final_floods.csv").exists():
        return
    d = pd.read_csv(TAB / "t20_final_floods.csv").sort_values("app_iou")
    fig, ax = plt.subplots(figsize=(10.5, 7))
    y = np.arange(len(d))
    ax.hlines(y, d.radar_iou, d.app_iou, color="#c4c9d1", lw=2, zorder=1)
    ax.axvline(0.75, color="#6b7280", lw=1, ls="--", zorder=0)
    ax.text(0.745, len(d) - 0.35, "goal 0.75", ha="right", va="bottom", fontsize=9, color="#374151")
    ax.scatter(d.radar_iou, y, s=70, color="#0072b2", edgecolor="white", zorder=3,
               label=f"radar only (mean {d.radar_iou.mean():.3f})")
    ax.scatter(d.app_iou, y, s=70, color="#009e73", marker="D", edgecolor="white", zorder=3,
               label=f"radar + satellite photo (mean {d.app_iou.mean():.3f})")
    ax.set_yticks(y, [f"{p.split(',')[0]}, {p.split(',')[-1].strip()} ({t[:4]})" for p, t in zip(d.place, d.flood_s1)], fontsize=9)
    ax.set_xlim(0, 1)
    ax.set_ylim(-0.6, len(d) + 0.4)
    ax.grid(axis="x", color="#eceff3")
    ax.set_axisbelow(True)
    ax.set_xlabel("water IoU against a water index of the photo")
    ax.set_title("18 new floods, never used for training or any choice", pad=30)
    ax.legend(frameon=False, ncol=2, loc="lower center", bbox_to_anchor=(0.5, 1.0))
    save(fig, "fig15_final_floods")


def input_encoding_chart():
    """Fig 13: how one Sentinel-1 chip becomes the 3-channel network input (train statistics, data/stats.json)."""
    st = json.loads((ROOT / "data" / "stats.json").read_text())
    files = sorted((ROOT / "data" / "processed" / "train").glob("*.npz"))[:80]
    s1 = max((np.load(f)["s1"].astype(np.float32) for f in files),
             key=lambda a: float(np.nanmean(a[0] < -18)))  # chip with the most dark (water-like) pixels
    ch = {"VV": s1[0], "VH": s1[1], "VV-VH": s1[0] - s1[1]}
    fig, ax = plt.subplots(2, 3, figsize=(13, 7))
    for k, (name, a) in enumerate(ch.items()):
        s = st[name]
        ax[0, k].imshow(np.clip(a, s["p1"], s["p99"]), cmap="gray")
        ax[0, k].set_title(f"{name} (dB), clipped to train p1..p99", fontsize=9)
        ax[0, k].axis("off")
        v = a[np.isfinite(a)]
        z = (np.clip(v, s["p1"], s["p99"]) - s["mean"]) / s["std"]
        ax[1, k].hist(z, bins=80, color=C["blue"], alpha=0.8)
        ax[1, k].set_title(f"z = (clip(x) − μ) / σ,  μ = {s['mean']:.1f},  σ = {s['std']:.2f}", fontsize=9)
        ax[1, k].set_xlabel("normalised value")
    fig.suptitle("Input encoding (feature F1): VV, VH and VV − VH, clipped and z-scored with train-only statistics; "
                 "±1 dB jitter added in training", fontsize=11, fontweight="bold")
    save(fig, "fig13_input_encoding")


def kd_weight_chart():
    """Fig 14: teacher soft label and the per-pixel KD weight w = c_t · (1 − cloud) · s2_valid on a real weak chip."""
    best, score = None, -1.0
    for f in sorted((ROOT / "data" / "teacher").glob("*.npz"))[:600]:
        z = np.load(f)
        cl, pt = z["cloud"] / 255.0, z["p_t"] / 255.0
        s = min(cl.mean(), 0.5) * min((pt > 0.5).mean(), 0.3) * z["s2_valid"].mean()
        if (ROOT / "data" / "processed" / "weak" / f.name).exists() and s > score:
            best, score = f, s
    z = np.load(best)
    pt, ct, cl, ok = z["p_t"] / 255.0, z["c_t"] / 255.0, z["cloud"] / 255.0, z["s2_valid"]
    w = ct * (1 - cl) * ok
    vv = np.load(ROOT / "data" / "processed" / "weak" / best.name)["s1"][0].astype(np.float32)
    panels = [(vv, "gray", "Sentinel-1 VV (dB): student input", None),
              (pt, "Blues", "teacher water probability p_t", (0, 1)),
              (ct, "viridis", "teacher confidence c_t = |2p_t − 1|", (0, 1)),
              (cl, "Greys", "s2cloudless cloud probability", (0, 1)),
              (w, "magma", "KD weight w = c_t · (1 − cloud) · valid", (0, 1))]
    fig, ax = plt.subplots(1, 5, figsize=(17, 3.9))
    for a, (img, cm, title, lim) in zip(ax, panels):
        im = a.imshow(img, cmap=cm, vmin=None if lim is None else lim[0], vmax=None if lim is None else lim[1])
        a.set_title(title, fontsize=9)
        a.axis("off")
        fig.colorbar(im, ax=a, fraction=0.046, pad=0.02)
    fig.suptitle(f"Reliability-weighted distillation on weak chip {best.stem}: cloudy or unsure teacher pixels "
                 "count less", fontsize=11, fontweight="bold")
    save(fig, "fig14_kd_weights")


def main() -> None:
    for f in (system_overview, student_architecture, training_step, inference_pipeline, repo_layout, dataset_chart,
              family_chart, budget_chart, label_efficiency_chart, precision_chart, curves_chart, external_chart,
              final_floods_chart, input_encoding_chart, kd_weight_chart):
        f()


if __name__ == "__main__":
    main()
