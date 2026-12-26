"""Paper figures (spec Section 16) -> results/figures/*.png + .pdf. All data read from run outputs.

  pipeline.pdf            method block diagram
  curves_full_vs_nof3     training losses + validation IoU (mean over seeds)
  confusion_test          pixel confusion matrix (FULL, test, pooled over seeds)
  qualitative             SAR VV | S2 RGB | label | teacher | student | error | uncertainty (>= 6 chips incl. India, Bolivia)
  reliability_diagram     before / after temperature scaling (FULL seed 0, test)
  risk_coverage           MC-dropout risk-coverage (FULL seed 0, test + Bolivia)
  failures                5 worst test chips of FULL seed 0
  ablation_bars           test / Bolivia water IoU per ablation (mean ± std)
  sweep_kd                validation sweep
"""
from __future__ import annotations

import json

import _common  # noqa: F401
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import FancyBboxPatch

from floodkd.evaluation import valid_mask
from floodkd.io import event_of, hand_path, load_splits, read_raster
from floodkd.utils import ROOT
from floodkd.viz import (ERROR_CMAP, ERROR_LABELS, LABEL_CMAP, METHOD_COLORS, OKABE, error_map, s1_gray, s2_rgb,
                         savefig)

FIG = ROOT / "results" / "figures"
RUNS = ROOT / "runs"


def fm(run: str) -> dict | None:
    f = RUNS / run / "final_metrics.json"
    return json.loads(f.read_text()) if f.exists() else None


# --------------------------------------------------------------------------- 1 pipeline
def pipeline() -> None:
    fig, ax = plt.subplots(figsize=(8.4, 2.9))
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 36)
    ax.axis("off")

    def box(x, y, w, h, text, color):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.6", fc=color, ec="#333", lw=0.8))
        ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=6.2)

    def arrow(x0, y0, x1, y1, label=""):
        ax.annotate("", (x1, y1), (x0, y0), arrowprops=dict(arrowstyle="->", lw=0.9, color="#333"))
        if label:
            ax.text((x0 + x1) / 2, (y0 + y1) / 2 + 1.2, label, ha="center", fontsize=6, color="#333")

    box(1, 25, 13, 7, "Sentinel-2 L1C\n(optical,\ntrain only)", "#e8f1fa")
    box(20, 25, 17, 7, "Prithvi-EO-2.0-300M\nteacher (frozen)", "#cfe3f5")
    box(20, 14, 17, 7, "s2cloudless\ncloud prob.", "#cfe3f5")
    box(44, 20, 18, 9, "reliability weight\n$w=c_t^{\\gamma}\\,(1-\\mathrm{cloud})\\,\\mathrm{valid}$", "#fde9c8")
    box(1, 3, 13, 7, "Sentinel-1 SAR\nVV, VH,\nVV−VH (F1)", "#e5f3ea")
    box(20, 3, 17, 7, "MobileNetV3 U-Net\nstudent (F2, F5)", "#c9e8d4")
    box(44, 3, 18, 9, "$L$ = Dice + Focal (F4)\n+ $\\lambda\\tau^2\\, w\\,$BCE$(q_s,q_t)$ (F3)", "#fde9c8")
    box(69, 3, 13, 7, "temperature\nscaling + MC (F5)", "#e5e5f5")
    box(86, 3, 13, 7, "INT8 ONNX\nCPU (F6)", "#e5e5f5")
    box(69, 20, 30, 9, "inference: SAR only\nwater map + uncertainty map", "#f3f3f3")
    arrow(14, 28.5, 20, 28.5)
    arrow(14, 27, 20, 18)
    arrow(37, 28.5, 44, 26, "$p_t, c_t$")
    arrow(37, 17.5, 44, 22)
    arrow(14, 6.5, 20, 6.5)
    arrow(37, 6.5, 44, 7.5, "$z_s$")
    arrow(53, 20, 53, 12)
    arrow(62, 7.5, 69, 6.5)
    arrow(82, 6.5, 86, 6.5)
    arrow(92, 10, 88, 20)
    savefig(fig, FIG / "pipeline.png")


# --------------------------------------------------------------------------- 2 curves
def curves() -> None:
    fig, ax = plt.subplots(1, 2, figsize=(7.2, 2.6))
    for rid in ("FULL", "NO_F3"):
        ms = [pd.read_csv(p / "metrics.csv") for p in sorted(RUNS.glob(f"{rid}_seed*")) if (p / "metrics.csv").exists()]
        if not ms:
            continue
        n = min(len(m) for m in ms)
        c = METHOD_COLORS[rid]
        sup = np.mean([m.loss_sup[:n] for m in ms], 0)
        ax[0].plot(sup, color=c, label=f"{rid} L_sup")
        if rid == "FULL":
            ax[0].plot(np.mean([m.loss_kd[:n] for m in ms], 0), color=c, ls="--", label="FULL L_kd")
        v = np.array([m.val_water_iou[:n] for m in ms])
        ax[1].plot(v.mean(0), color=c, label=f"{rid} ({len(ms)} seeds)")
        if len(ms) > 1:
            ax[1].fill_between(range(n), v.min(0), v.max(0), color=c, alpha=0.15)
    ax[0].set_xlabel("epoch")
    ax[0].set_ylabel("training loss")
    ax[0].legend(frameon=False, fontsize=7)
    ax[1].set_xlabel("epoch")
    ax[1].set_ylabel("validation water IoU")
    ax[1].legend(frameon=False, fontsize=7)
    savefig(fig, FIG / "curves_full_vs_nof3.png")


# --------------------------------------------------------------------------- 3 confusion
def confusion() -> None:
    tp = fp = fn = tn = 0
    for p in RUNS.glob("FULL_seed*"):
        m = fm(p.name)
        if m and "test" in m:
            tp, fp, fn, tn = tp + m["test"]["tp"], fp + m["test"]["fp"], fn + m["test"]["fn"], tn + m["test"]["tn"]
    if tp + fp + fn + tn == 0:
        return
    cm = np.array([[tn, fp], [fn, tp]], float)
    fig, ax = plt.subplots(1, 2, figsize=(6.6, 3), layout="constrained")
    for a, mat, t, fmt in ((ax[0], cm / 1e6, "million pixels", "{:.2f}"), (ax[1], cm / cm.sum(1, keepdims=True), "share of each true class", "{:.3f}")):
        a.imshow(mat, cmap="Blues")
        for i in range(2):
            for j in range(2):
                a.text(j, i, fmt.format(mat[i, j]), ha="center", va="center",
                       color="white" if mat[i, j] > mat.max() / 2 else "black", fontsize=8)
        a.set_xticks([0, 1], ["non-water", "water"])
        a.set_yticks([0, 1], ["non-water", "water"])
        a.set_xlabel("predicted")
        a.set_ylabel("true")
        a.set_title(t)
    fig.suptitle("FULL, test split (pooled over seeds)")
    savefig(fig, FIG / "confusion_test.png")


# --------------------------------------------------------------------------- 4 qualitative
def load_pred(run: str, split: str, cid: str):
    f = RUNS / run / "preds" / split / f"{cid}.npz"
    if not f.exists():
        return None, None
    z = np.load(f)
    return z["prob"] / 255.0, (z["unc"] / 255.0 if "unc" in z.files else None)


def panel_rows(chips: list[tuple[str, str]], run: str, path, title: str) -> None:
    raw = ROOT / "data" / "raw"
    cols = ["SAR VV", "S2 RGB", "label", "teacher p (S2)", "student p (SAR)", "error", "uncertainty"]
    fig, ax = plt.subplots(len(chips), len(cols), figsize=(10.5, 1.6 * len(chips)))
    ax = np.atleast_2d(ax)
    for r, (split, cid) in enumerate(chips):
        z = np.load(ROOT / "data" / "processed" / split / f"{cid}.npz")
        s1, y = z["s1"].astype(np.float32), z["label"]
        s2 = read_raster(hand_path(raw, cid, "S2Hand"))
        tf = ROOT / "data" / "teacher_eval" / f"{cid}.npz"
        tp = np.load(tf)["p_t"] / 255.0 if tf.exists() else np.zeros_like(y, float)
        prob, unc = load_pred(run, split, cid)
        if prob is None:
            prob = np.zeros_like(y, float)
        v = valid_mask(y, s1)
        e = error_map(prob >= 0.5, y, v)
        iou = ((prob >= 0.5) & (y == 1) & v).sum() / max((((prob >= 0.5) | (y == 1)) & v).sum(), 1)
        ims = [(s1_gray(s1[0]), "gray", None), (s2_rgb(s2), None, None), (y, LABEL_CMAP, (-1, 1)),
               (tp, "viridis", (0, 1)), (prob, "viridis", (0, 1)), (e, ERROR_CMAP, (0, 4)),
               (unc if unc is not None else np.zeros_like(prob), "magma", (0, 1))]
        for c, (im, cm, lim) in enumerate(ims):
            a = ax[r, c]
            a.imshow(im, cmap=cm, vmin=lim[0] if lim else None, vmax=lim[1] if lim else None, interpolation="nearest")
            a.set_xticks([])
            a.set_yticks([])
            if r == 0:
                a.set_title(cols[c])
        ax[r, 0].set_ylabel(f"{cid}\n{split}, IoU {iou:.2f}", fontsize=6)
    handles = [plt.Rectangle((0, 0), 1, 1, color=ERROR_CMAP(i)) for i in range(5)]
    fig.legend(handles, ERROR_LABELS, loc="lower center", ncol=5, frameon=False, fontsize=7)
    fig.suptitle(title, fontsize=9)
    savefig(fig, path)


def qualitative() -> None:
    run = "FULL_seed0"
    if not (RUNS / run / "preds").exists():
        return
    sp = load_splits(ROOT / "data" / "splits")
    rep = pd.read_csv(ROOT / "results" / "data_report.csv").set_index("chip_id")
    pick = []
    for ev in ("India", "USA", "Paraguay", "Ghana", "Spain"):
        c = [i for i in sp["test"] if event_of(i) == ev]
        c = sorted(c, key=lambda i: -rep.loc[i, "water_pct_of_labelled"])
        if c:
            pick.append(("test", c[min(1, len(c) - 1)]))
    b = sorted(sp["bolivia"], key=lambda i: -rep.loc[i, "water_pct_of_labelled"])
    pick += [("bolivia", b[0]), ("bolivia", b[3])]
    panel_rows(pick, run, FIG / "qualitative.png", "FULL (seed 0): SAR-only prediction vs. optical teacher")

    pc = pd.read_csv(RUNS / run / "per_chip_test.csv")
    pc = pc[(pc.tp + pc.fn) > 2000].sort_values("iou").head(5)
    panel_rows([("test", c) for c in pc.chip_id], run, FIG / "failures.png", "Failure cases: 5 worst test chips (FULL seed 0)")


# --------------------------------------------------------------------------- 5/6 calibration & risk-coverage
def calibration_figs() -> None:
    m = fm("FULL_seed0")
    if not m or "test" not in m:
        return
    fig, ax = plt.subplots(1, 2, figsize=(6.4, 2.9))
    for a, split in zip(ax, ("test", "bolivia")):
        s = m[split]
        a.plot([0, 1], [0, 1], "k:", lw=0.8)
        for key, lab, c in (("reliability_raw", f"T=1 (ECE {100 * s['ece_raw']:.2f}%)", OKABE["vermillion"]),
                            ("reliability_cal", f"T={m['temperature']:.2f} (ECE {100 * s['ece_cal']:.2f}%)", OKABE["blue"])):
            d = s[key]
            a.plot(d["mean_conf"], d["frac_pos"], "o-", ms=3, color=c, label=lab)
        a.set_xlabel("predicted water probability")
        a.set_ylabel("observed water frequency")
        a.set_title(split)
        a.legend(frameon=False, fontsize=7)
    savefig(fig, FIG / "reliability_diagram.png")

    if "mc" in m["test"]:
        fig, ax = plt.subplots(1, 2, figsize=(6.4, 2.7))
        for split, c in (("test", OKABE["blue"]), ("bolivia", OKABE["orange"])):
            rc = m[split]["mc"]["risk_coverage"]
            ax[0].plot(rc["coverage"], rc["error"], "o-", ms=2.5, color=c,
                       label=f"{split} (AUROC {m[split]['mc']['auroc_unc_error']:.2f})")
            ax[1].plot(rc["coverage"], rc["water_iou"], "o-", ms=2.5, color=c, label=split)
        ax[0].set_xlabel("coverage (most certain fraction kept)")
        ax[0].set_ylabel("pixel error rate")
        ax[1].set_xlabel("coverage")
        ax[1].set_ylabel("water IoU")
        ax[0].legend(frameon=False, fontsize=7)
        ax[1].legend(frameon=False, fontsize=7)
        savefig(fig, FIG / "risk_coverage.png")


# --------------------------------------------------------------------------- ablation + sweep
def ablation_bars() -> None:
    f = ROOT / "results" / "all_runs.csv"
    if not f.exists():
        return
    df = pd.read_csv(f)
    order = [r for r in ["FULL", "NO_F1", "NO_F2", "F3_UNIFORM", "NO_F3", "NO_F4", "NO_F5", "FULL_R34", "WEAK_INDEX",
                          "FULL_CLOUDCAL", "FULL_WEAK4K"]
             if r in set(df.run_id)]
    if not order:
        return
    fig, ax = plt.subplots(1, 2, figsize=(7.2, 2.7), sharey=False)
    for a, split in zip(ax, ("test", "bolivia")):
        g = df[df.run_id.isin(order)].groupby("run_id")[f"{split}_water_iou"]
        mu, sd = g.mean().reindex(order), g.std().reindex(order).fillna(0)
        a.bar(range(len(order)), mu, yerr=sd, color=[METHOD_COLORS.get(r, "#888") for r in order], capsize=2,
              edgecolor="#333", lw=0.5)
        a.set_xticks(range(len(order)), order, rotation=45, ha="right", fontsize=7)
        a.set_ylim(max(0, mu.min() - 0.08), min(1, mu.max() + 0.05))
        a.set_title(f"{split} water IoU")
        if "FULL" in mu:
            a.axhline(mu["FULL"], color=METHOD_COLORS["FULL"], ls=":", lw=0.8)
    savefig(fig, FIG / "ablation_bars.png")


def sweep() -> None:
    f = ROOT / "results" / "tables" / "sweep_kd.csv"
    if not f.exists():
        return
    d = pd.read_csv(f).sort_values("best_val_water_iou")
    fig, ax = plt.subplots(figsize=(4.2, 2.6))
    ax.barh(d.tag, d.best_val_water_iou, color=[OKABE["blue"] if t == "default" else OKABE["grey"] for t in d.tag])
    ax.set_xlim(d.best_val_water_iou.min() - 0.02, d.best_val_water_iou.max() + 0.01)
    ax.set_xlabel("best validation water IoU (seed 0)")
    savefig(fig, FIG / "sweep_kd.png")


def main() -> None:
    FIG.mkdir(parents=True, exist_ok=True)
    for fn in (pipeline, curves, confusion, qualitative, calibration_figs, ablation_bars, sweep):
        try:
            fn()
            print("ok  ", fn.__name__)
        except Exception as e:  # noqa: BLE001 - keep going, report
            print("FAIL", fn.__name__, repr(e))


if __name__ == "__main__":
    main()
