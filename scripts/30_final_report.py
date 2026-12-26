"""Final roll-up of every logged run: all pixel metrics, per family, per split (no new training, no new inference).

Reads runs/*/final_metrics.json (written by 10_evaluate.py) and writes
  results/tables/t13_all_runs.csv     one row per run x split, every metric + Cohen's kappa
  results/tables/t13_families.csv     mean and std over seeds per family x split
  results/tables/t13_families.md      the same as Markdown (used in docs/RESULTS.md)
  results/tables/t13_worked_example.md  the metric formulas worked through on one real confusion matrix
  results/tables/t14_budget.csv/.md   training-budget study (D36): paired Wilcoxon on seed-mean per-chip IoU
  docs/RESULTS.md (appendix A)         the family table, refreshed between its <!-- t13 --> markers

    python scripts/30_final_report.py
"""
from __future__ import annotations

import json
import math
import re
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RUNS, TAB = ROOT / "runs", ROOT / "results" / "tables"
SPLITS = ("valid", "test", "bolivia")
METRICS = ("water_iou", "f1", "precision", "recall", "accuracy", "miou", "kappa", "ece")

# Family -> (group, one-line description). Order = order in the report.
FAMILIES = {
    "TEACHER_S2": ("teacher", "Prithvi-EO-2.0-300M teacher, Sentinel-2 optical input (upper reference, needs clear sky)"),
    "Otsu": ("baseline", "Otsu threshold per chip on VH"),
    "Otsu_global": ("baseline", "One Otsu threshold fitted on train"),
    "Otsu_s1hand": ("baseline", "Dataset's own S1 Otsu label"),
    "UNET_R34_SUP": ("baseline", "U-Net ResNet-34, supervised, no KD (24.4 M)"),
    "SEGFORMER_B0": ("baseline", "SegFormer-B0, supervised, no KD (3.7 M)"),
    "TERRAMIND_TINY_S1": ("baseline", "TerraMind-tiny SAR foundation model, fine-tuned"),
    "NO_F3": ("main", "Student, no distillation (supervised MobileNetV3 U-Net, 6.7 M)"),
    "FULL": ("main", "Student + optical KD, all features F1-F5 (shipped model family)"),
    "FULL_R34": ("main", "Same recipe, ResNet-34 student (24.4 M)"),
    "NO_F1": ("ablation", "without F1 (SAR encoding VV, VH, VV-VH + dB jitter; raw VV, VH only)"),
    "NO_F2": ("ablation", "without F2 (ImageNet encoder initialisation; random init)"),
    "F3_UNIFORM": ("ablation", "F3 KD with uniform pixel weights (no confidence x cloud weighting)"),
    "NO_F4": ("ablation", "without F4 (Dice + Focal loss; plain BCE instead)"),
    "NO_F5": ("ablation", "without F5 (dropout, temperature scaling, MC-dropout)"),
    "WEAK_INDEX": ("ablation", "KD targets = water-index weak labels instead of the teacher"),
    "FULL_CLOUDCAL": ("ablation", "cloud term calibrated on train hand labels (isotonic)"),
    "FULL_frac50": ("labels", "FULL with 50 % of hand labels"),
    "NO_F3_frac50": ("labels", "no KD with 50 % of hand labels"),
    "FULL_frac25": ("labels", "FULL with 25 % of hand labels"),
    "NO_F3_frac25": ("labels", "no KD with 25 % of hand labels"),
    "FULL_WEAK4K": ("followup", "KD on all 3,993 weak chips"),
    "FULL_W4K_TTA": ("followup", "KD on 3,993 chips, teacher averaged over 4 flips"),
    "FULL_W4K_TTA_frac25": ("followup", "same, 25 % labels"),
    "FULL_MT": ("followup", "+ mean-teacher consistency"),
    "FULL_MT_AGREE": ("followup", "+ mean-teacher, KD weight = teacher/EMA agreement"),
    "FULL_MT_frac25": ("followup", "+ mean-teacher, 25 % labels (seed 2 collapsed)"),
    "FULL_2STEP": ("followup", "SAR-to-SAR second distillation from a ResNet-34 ensemble"),
    "FULL_CROP512": ("followup", "whole 512 x 512 chips instead of 256 x 256 crops (seed 0 only)"),
    "NO_F3_CROP512": ("followup", "no KD, whole 512 x 512 chips (seed 0 only)"),
    "FULL_AUX": ("followup", "+ JRC water occurrence, height above low ground, slope (5 input bands)"),
    "FULL_NEG": ("followup", "+ 42 desert / wet-snow negative chips (seed 0 only, learned a shortcut)"),
    "FULL_NEGJRC": ("followup", "+ 42 negatives + 28 same-source JRC water chips"),
    "NO_F3_S4": ("budget", "no KD, 4x optimiser steps per epoch (D36)"),
    "FULL_S4": ("budget", "KD on 1,000 weak chips, 4x steps (D36)"),
    "FULL_WEAK4K_S4": ("budget", "KD on all 3,993 weak chips, 4x steps (D36)"),
    "FULL_WEAK4K_S8": ("budget", "KD on all 3,993 weak chips, 8x steps (D36)"),
}

# Training-budget study (D36): A vs B pairs for paired tests.
BUDGET_PAIRS = [("NO_F3_S4", "NO_F3"), ("FULL_S4", "FULL"), ("FULL_WEAK4K_S4", "FULL_WEAK4K"),
                ("FULL_S4", "NO_F3_S4"), ("FULL_WEAK4K_S4", "NO_F3_S4"), ("FULL_WEAK4K_S8", "NO_F3_S4"),
                ("FULL_WEAK4K_S4", "FULL_S4"), ("FULL_WEAK4K_S8", "FULL_WEAK4K_S4")]


def kappa(tp: float, fp: float, fn: float, tn: float) -> float:
    n = tp + fp + fn + tn
    po = (tp + tn) / n
    pe = ((tp + fp) * (tp + fn) + (fn + tn) * (fp + tn)) / n**2
    return (po - pe) / (1 - pe)


def family_of(run_dir: str) -> str:
    return re.sub(r"_seed\d+$", "", run_dir)


def collect() -> pd.DataFrame:
    rows = []
    for p in sorted(RUNS.glob("*/final_metrics.json")):
        if p.parent.name.startswith("_"):
            continue
        d = json.loads(p.read_text())
        for s in SPLITS:
            m = d.get(s)
            if not m:
                continue
            r = {"run": p.parent.name, "family": family_of(p.parent.name), "seed": d.get("seed", 0), "split": s,
                 "params": d.get("params"), **{k: m.get(k) for k in ("tp", "fp", "fn", "tn")}}
            for k in METRICS:
                r[k] = m.get(k)
            r["kappa"] = kappa(m["tp"], m["fp"], m["fn"], m["tn"])
            r["chip_mean_iou"] = m.get("chip_mean_iou")
            rows.append(r)
    return pd.DataFrame(rows)


def summarise(df: pd.DataFrame) -> pd.DataFrame:
    out = []
    for fam, (group, desc) in FAMILIES.items():
        for s in SPLITS:
            g = df[(df.family == fam) & (df.split == s)]
            if g.empty:
                continue
            r = {"family": fam, "group": group, "description": desc, "split": s, "seeds": len(g)}
            for k in METRICS:
                v = g[k].astype(float)
                r[k] = v.mean()
                r[k + "_std"] = v.std(ddof=1) if len(v) > 1 else math.nan
            out.append(r)
    return pd.DataFrame(out)


def fmt(m: float, s: float) -> str:
    if m is None or (isinstance(m, float) and math.isnan(m)):
        return "–"
    return f"{m:.3f}" if (s is None or math.isnan(s)) else f"{m:.3f} ± {s:.3f}"


def markdown(fam: pd.DataFrame) -> str:
    lines = ["| Group | Model / run | Seeds | Valid IoU | Test IoU | Bolivia IoU | Test F1 | Test precision | "
             "Test recall | Test OA | Test κ |", "|---|---|---|---|---|---|---|---|---|---|---|"]
    for f in FAMILIES:
        sub = fam[fam.family == f].set_index("split")
        if sub.empty:
            continue
        t = sub.loc["test"]
        cell = {s: (fmt(sub.loc[s, "water_iou"], sub.loc[s, "water_iou_std"]) if s in sub.index else "–")
                for s in SPLITS}
        lines.append(f"| {t.group} | `{f}` — {t.description} | {int(t.seeds)} | {cell['valid']} | {cell['test']} | "
                     f"{cell['bolivia']} | {t.f1:.3f} | {t.precision:.3f} | {t.recall:.3f} | {t.accuracy:.3f} | "
                     f"{t.kappa:.3f} |")
    return "\n".join(lines)


def shipped_run(df: pd.DataFrame) -> str:
    """The first app model, which docs/RESULTS.md calls "shipped" (D37), else FULL_seed0."""
    run = "FULL_WEAK4K_S8_seed0"
    return run if ((df.run == run) & (df.split == "test")).any() else "FULL_seed0"


def worked_example(df: pd.DataFrame) -> str:
    run = shipped_run(df)
    r = df[(df.run == run) & (df.split == "test")].iloc[0]
    tp, fp, fn, tn = (int(r[k]) for k in ("tp", "fp", "fn", "tn"))
    n = tp + fp + fn + tn
    iou_w, iou_l = tp / (tp + fp + fn), tn / (tn + fp + fn)
    p, rc = tp / (tp + fp), tp / (tp + fn)
    f1 = 2 * p * rc / (p + rc)
    oa = (tp + tn) / n
    pe = ((tp + fp) * (tp + fn) + (fn + tn) * (fp + tn)) / n**2
    k = (oa - pe) / (1 - pe)
    return "\n".join([
        f"Worked example: shipped run, `{run}` (PyTorch FP32 checkpoint), Sen1Floods11 **test** split, "
        "all 90 chips pooled (pixels with label −1 or no radar are excluded).", "",
        "| | label water | label land |", "|---|---|---|",
        f"| **predicted water** | TP = {tp:,} | FP = {fp:,} |",
        f"| **predicted land** | FN = {fn:,} | TN = {tn:,} |", "",
        f"N = TP + FP + FN + TN = {n:,} labelled pixels", "",
        f"- Water IoU = TP / (TP + FP + FN) = {tp:,} / {tp + fp + fn:,} = **{iou_w:.4f}**",
        f"- Land IoU = TN / (TN + FP + FN) = {tn:,} / {tn + fp + fn:,} = {iou_l:.4f}",
        f"- mIoU = (water IoU + land IoU) / 2 = {(iou_w + iou_l) / 2:.4f}",
        f"- Precision = TP / (TP + FP) = {p:.4f}  (of the pixels called water, this share is water)",
        f"- Recall = TP / (TP + FN) = {rc:.4f}  (of the real water, this share was found)",
        f"- F1 (= Dice) = 2·P·R / (P + R) = {f1:.4f}  (also = 2·IoU / (1 + IoU) = {2 * iou_w / (1 + iou_w):.4f})",
        f"- Overall accuracy = (TP + TN) / N = {oa:.4f}",
        f"- Chance agreement p_e = [(TP+FP)(TP+FN) + (FN+TN)(FP+TN)] / N² = {pe:.4f}",
        f"- Cohen's κ = (OA − p_e) / (1 − p_e) = {k:.4f}",
    ])


def chip_iou(family: str, split: str) -> pd.Series | None:
    """Per-chip water IoU averaged over the seeds of one family (None if any seed is missing)."""
    files = sorted(RUNS.glob(f"{family}_seed*/per_chip_{split}.csv"))
    files = [f for f in files if family_of(f.parent.name) == family]
    if not files:
        return None
    return pd.concat([pd.read_csv(f) for f in files]).groupby("chip_id").iou.mean()


def budget_table() -> pd.DataFrame:
    from scipy.stats import wilcoxon
    rows = []
    for a, b in BUDGET_PAIRS:
        for s in ("test", "bolivia"):
            A, B = chip_iou(a, s), chip_iou(b, s)
            if A is None or B is None:
                continue
            j = A.index.intersection(B.index)
            d = (A[j] - B[j]).to_numpy()
            rows.append({"A": a, "B": b, "split": s, "chips": len(j), "mean chip IoU diff (pts)": round(100 * d.mean(), 2),
                         "A wins": int((d > 0).sum()), "p (Wilcoxon)": float(wilcoxon(d).pvalue) if np.any(d) else 1.0})
    return pd.DataFrame(rows)


def main() -> None:
    df = collect()
    df.to_csv(TAB / "t13_all_runs.csv", index=False)
    fam = summarise(df)
    fam.to_csv(TAB / "t13_families.csv", index=False)
    (TAB / "t13_families.md").write_text(markdown(fam) + "\n", encoding="utf-8")
    if ((df.run == shipped_run(df)) & (df.split == "test")).any():
        (TAB / "t13_worked_example.md").write_text(worked_example(df) + "\n", encoding="utf-8")
    rep = ROOT / "docs" / "RESULTS.md"            # refresh the appendix table between its markers
    if rep.exists():
        txt = rep.read_text(encoding="utf-8")
        i, j = txt.find("<!-- t13:start -->"), txt.find("<!-- t13:end -->")
        if 0 <= i < j:
            txt = txt[:i] + "<!-- t13:start -->\n" + markdown(fam) + "\n" + txt[j:]
            rep.write_text(txt, encoding="utf-8")
    bud = budget_table()
    if len(bud):
        bud.to_csv(TAB / "t14_budget.csv", index=False)
        md = ["| A | B | Split | Chips | Δ mean chip IoU (pts) | A wins | p (Wilcoxon) |", "|---|---|---|---|---|---|---|"]
        md += [f"| `{r.A}` | `{r.B}` | {r.split} | {r.chips} | {r[4]:+.2f} | {r[5]} | {r[6]:.3g} |" for r in bud.itertuples(index=False)]
        (TAB / "t14_budget.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    missing = sorted(set(df.family) - set(FAMILIES))
    print(f"{df.run.nunique()} runs, {len(fam)} family x split rows -> {TAB}")
    if missing:
        print("not in the report (no description):", ", ".join(missing))
    g = fam.set_index(["family", "split"])
    if not all((f, "test") in g.index for f in ("TEACHER_S2", "FULL", "NO_F3")):
        return
    t, s, n = (g.loc[(f, "test"), "water_iou"] for f in ("TEACHER_S2", "FULL", "NO_F3"))
    print(f"teacher {t:.4f}  FULL {s:.4f}  NO_F3 {n:.4f}  -> KD closes {100 * (s - n) / (t - n):.1f} % of the "
          f"student-teacher test gap; student reaches {100 * s / t:.1f} % of teacher IoU")


if __name__ == "__main__":
    main()
