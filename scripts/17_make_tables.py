"""Aggregate all logged runs into the paper tables (spec Section 16) - CSV + LaTeX in results/tables/.

  all_runs.csv         one row per run directory with final_metrics.json
  t1_dataset.csv       chips / water % / events per split
  t2_comparison.csv    baselines vs proposed (mean ± std over seeds; test + Bolivia; params; latency)
  t3_ablation.csv      FULL vs each -Fi: mean ± std, Δ vs FULL, Wilcoxon p (per-chip IoU, seed-averaged)
  t4_calibration.csv   ECE before / after temperature scaling, MC-dropout AUROC
  t5_compression.csv   FP32 / FP16 / INT8 (copied from 14_benchmark_cpu.py output)
  t6_hparams.csv       hyper-parameters and hardware
  t9_external.tex, t14_budget.tex   paper versions of the unseen-flood and training-length results
Numbers are only ever read from run outputs; missing cells are 'TBD'.
"""
from __future__ import annotations

import json
import sys

import _common  # noqa: F401
import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

from floodkd.utils import ROOT, load_config

RUNS, OUT = ROOT / "runs", ROOT / "results" / "tables"
ABLATIONS = ["FULL", "NO_F1", "NO_F2", "F3_UNIFORM", "NO_F3", "NO_F4", "NO_F5", "WEAK_INDEX", "FULL_CLOUDCAL",
             "FULL_WEAK4K"]
COMPARE = ["Otsu", "Otsu_global", "Otsu_s1hand", "UNET_R34_SUP", "SEGFORMER_B0", "TERRAMIND_TINY_S1", "NO_F3",
           "FULL", "FULL_R34", "TEACHER_S2"]
NICE = {"Otsu": "Otsu (per chip, VH)", "Otsu_global": "Otsu (global train threshold)",
        "Otsu_s1hand": "Otsu (dataset S1OtsuLabelHand)", "UNET_R34_SUP": "U-Net R34, supervised",
        "SEGFORMER_B0": "SegFormer-B0, supervised", "TERRAMIND_TINY_S1": "TerraMind-tiny (S1), fine-tuned",
        "NO_F3": "MobileNetV3 U-Net, no KD", "FULL": "**Ours** MobileNetV3 U-Net + optical KD (F1–F5)",
        "FULL_R34": "Ours, ResNet-34 student", "TEACHER_S2": "Prithvi-EO-2.0 teacher (S2 optical, reference)"}


def collect() -> pd.DataFrame:
    rows = []
    for f in sorted(RUNS.glob("*/final_metrics.json")):
        if f.parent.name.startswith("_"):
            continue
        m = json.loads(f.read_text())
        r = {"run_dir": f.parent.name, "run_id": m.get("run_id"), "seed": m.get("seed"), "params": m.get("params"),
             "size_mb": m.get("size_mb"), "temperature": m.get("temperature"),
             "best_val_water_iou": m.get("best_val_water_iou")}
        for split in ("valid", "test", "bolivia"):
            s = m.get(split)
            if not s:
                continue
            for k in ("water_iou", "iou_ci_lo", "iou_ci_hi", "miou", "f1", "precision", "recall", "accuracy",
                      "chip_mean_iou", "ece_raw", "ece_cal", "brier_raw", "nll_raw", "nll_cal", "tp", "fp", "fn", "tn"):
                if k in s:
                    r[f"{split}_{k}"] = s[k]
            if "mc" in s:
                r[f"{split}_mc_water_iou"] = s["mc"]["water_iou"]
                r[f"{split}_mc_ece"] = s["mc"]["ece"]
                r[f"{split}_mc_auroc"] = s["mc"]["auroc_unc_error"]
        rows.append(r)
    return pd.DataFrame(rows)


def pm(x: pd.Series, d: int = 4, scale: float = 1.0) -> str:
    x = x.dropna() * scale
    if len(x) == 0:
        return "TBD"
    if len(x) == 1:
        return f"{x.iloc[0]:.{d}f}"
    return f"{x.mean():.{d}f} ± {x.std(ddof=1):.{d}f}"


def chip_iou(run_id: str, split: str) -> pd.Series | None:
    """Per-chip IoU averaged over all seeds of a run id (index = chip id)."""
    fs = [p / f"per_chip_{split}.csv" for p in RUNS.glob(f"{run_id}_seed*") if (p / f"per_chip_{split}.csv").exists()]
    if not fs:
        return None
    return pd.concat([pd.read_csv(f).set_index("chip_id")["iou"] for f in fs], axis=1).mean(axis=1)


def save(df: pd.DataFrame, name: str, caption: str, tex_df: pd.DataFrame | None = None) -> None:
    """CSV + IEEE two-column LaTeX table (tex_df: a version with paper-style headings)."""
    df.to_csv(OUT / f"{name}.csv", index=False)
    write_tex(df if tex_df is None else tex_df, name, caption)


def write_tex(df: pd.DataFrame, name: str, caption: str) -> None:
    tex = df.to_latex(index=False, escape=True, caption=caption, label=f"tab:{name}", column_format="l" + "c" * (df.shape[1] - 1))
    for u, latex in TEX_SYMBOLS.items():  # pdflatex rejects Greek / math Unicode in text mode
        tex = tex.replace(u, latex)
    # IEEE two-column: span both columns and shrink wide tables to the text width
    tex = (tex.replace("\\begin{table}", "\\begin{table*}[t]\n\\centering").replace("\\end{table}", "\\end{table*}")
           .replace("\\begin{tabular}", "\\resizebox{\\textwidth}{!}{%\n\\begin{tabular}")
           .replace("\\end{tabular}", "\\end{tabular}}"))
    (OUT / f"{name}.tex").write_text(tex.replace("**", ""), encoding="utf-8")


TEX_SYMBOLS = {"±": r"$\pm$", "Δ": r"$\Delta$", "−": r"$-$", "λ": r"$\lambda$", "τ": r"$\tau$", "γ": r"$\gamma$",
               "α": r"$\alpha$", "²": r"$^2$", "×": r"$\times$", "≥": r"$\geq$", "–": "--"}


def paper_followups(df: pd.DataFrame) -> None:
    """LaTeX versions of the training-length study (D36) and the unseen floods (D27), from their logged tables."""
    rows = []
    for rid, weak, steps in (("NO_F3", "0", "1"), ("NO_F3_S4", "0", "4"), ("FULL", "1,000", "1"), ("FULL_S4", "1,000", "4"),
                             ("FULL_WEAK4K", "3,993", "1"), ("FULL_WEAK4K_S4", "3,993", "4"),
                             ("FULL_WEAK4K_S8", "3,993", "8")):
        g = df[df.run_id == rid]
        if len(g):
            rows.append({"Run": rid, "Teacher-labelled chips": weak, "Training length": f"{steps}×",
                         **{n: pm(g[f"{s}_water_iou"], 3) for n, s in
                            (("Valid IoU", "valid"), ("Test IoU", "test"), ("Bolivia IoU", "bolivia"))}})
    if len(rows) == 7:
        write_tex(pd.DataFrame(rows), "t14_budget", "Training-length study (follow-up, 3 seeds): longer training pays off "
                  "only with distillation.")
    if (OUT / "t9_external.csv").exists():
        e = pd.read_csv(OUT / "t9_external.csv").dropna(subset=["student_iou"])
        t = pd.DataFrame({"Flood": e.place.str.split(",").str[0] + ", " + e.flood_s1.str[:4],
                          "Teacher IoU (optical)": e.teacher_iou, "Student IoU (radar)": e.student_iou,
                          "Student precision": e.student_precision, "Student recall": e.student_recall,
                          "VV threshold IoU": e.vv_threshold_iou})
        t = pd.concat([t, pd.DataFrame([{"Flood": "Mean", **t.iloc[:, 1:].mean()}])], ignore_index=True)
        write_tex(t.map(lambda v: f"{v:.3f}" if isinstance(v, float) else v), "t9_external",
                  "Teacher and deployed INT8 student on 16 floods from 2021--2026, scored against a Sentinel-2 water index on "
                  "cloud-free pixels (approximate reference).")


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")  # the tables hold Greek letters; Windows consoles default to cp1252
    OUT.mkdir(parents=True, exist_ok=True)
    df = collect()
    df.to_csv(ROOT / "results" / "all_runs.csv", index=False)
    print(f"{len(df)} runs collected")

    # ---- T1 dataset
    rep = pd.read_csv(ROOT / "results" / "data_report_summary.csv")
    full = pd.read_csv(ROOT / "results" / "data_report.csv")
    t1 = rep[rep.event == "ALL"][["split", "chips", "n_labelled", "water_pct", "s1_nan_pct", "label_nodata_pct"]].copy()
    t1["events"] = t1.split.map(full.groupby("split").event.nunique())
    t1 = t1.round(2)
    weak = ROOT / "data" / "splits" / "weak_selected.csv"
    if weak.exists():
        w = pd.read_csv(weak)
        t1 = pd.concat([t1, pd.DataFrame([{"split": "weak (selected, unlabelled)", "chips": len(w), "n_labelled": 0,
                                           "events": w.event.nunique()}])], ignore_index=True)
    nice = pd.DataFrame({"Split": t1.split, "Chips": t1.chips, "Flood events": t1.events,
                         "Labelled pixels (M)": (t1.n_labelled / 1e6).map("{:.1f}".format),
                         **{n: t1[c].map(lambda v: "–" if pd.isna(v) else f"{v:.1f}") for n, c in
                            (("Water (%)", "water_pct"), ("No radar data (%)", "s1_nan_pct"),
                             ("No label (%)", "label_nodata_pct"))}})
    save(t1, "t1_dataset", "Sen1Floods11 splits used in this study.", nice)

    # ---- latency per architecture (FP32 ONNX, CPU) if benchmarked
    lat = {}
    bj = ROOT / "results" / "tables" / "arch_latency.csv"
    if bj.exists():
        lat = pd.read_csv(bj).set_index("run_id")["lat_med_ms_allthr"].to_dict()

    # ---- T2 comparison
    rows = []
    for rid in COMPARE:
        g = df[df.run_id == rid]
        if g.empty:
            rows.append({"Method": NICE.get(rid, rid), "Input": "S2" if rid == "TEACHER_S2" else "S1",
                         "Seeds": 0, "Test water IoU": "TBD", "Bolivia water IoU": "TBD", "Test F1": "TBD",
                         "Params (M)": "TBD", "CPU ms": "TBD"})
            continue
        rows.append({"Method": NICE.get(rid, rid), "Input": "S2" if rid == "TEACHER_S2" else "S1", "Seeds": len(g),
                     "Test water IoU": pm(g.test_water_iou), "Bolivia water IoU": pm(g.bolivia_water_iou),
                     "Test F1": pm(g.test_f1),
                     "Params (M)": f"{g.params.iloc[0] / 1e6:.2f}" if pd.notna(g.params.iloc[0]) and g.params.iloc[0] else "0",
                     "CPU ms": f"{lat[rid]:.0f}" if rid in lat else "–"})
    save(pd.DataFrame(rows), "t2_comparison", "Comparison with baselines (SAR-only input at inference unless noted).")

    # ---- T3 ablation
    full_chips = {s: chip_iou("FULL", s) for s in ("test", "bolivia")}
    full_mean = {s: df[df.run_id == "FULL"][f"{s}_water_iou"].mean() for s in ("test", "bolivia")}
    rows = []
    for rid in ABLATIONS:
        g = df[df.run_id == rid]
        r = {"Run": rid, "Seeds": len(g), "Val IoU": pm(g.best_val_water_iou) if len(g) else "TBD"}
        for s in ("test", "bolivia"):
            col = f"{s}_water_iou"
            r[f"{s.capitalize()} IoU"] = pm(g[col]) if len(g) and col in g else "TBD"
            if rid != "FULL" and len(g) and col in g:
                r[f"Δ{s.capitalize()} (pts)"] = f"{100 * (g[col].mean() - full_mean[s]):+.2f}"
                a, b = full_chips[s], chip_iou(rid, s)
                if a is not None and b is not None:
                    j = a.index.intersection(b.index)
                    diff = (a[j] - b[j]).to_numpy()
                    r[f"p {s}"] = f"{wilcoxon(diff).pvalue:.3g}" if np.any(diff != 0) else "1"
            elif rid == "FULL":
                r[f"Δ{s.capitalize()} (pts)"] = "–"
                r[f"p {s}"] = "–"
        r["Test ECE (cal)"] = pm(g.test_ece_cal) if len(g) and "test_ece_cal" in g else "TBD"
        rows.append(r)
    save(pd.DataFrame(rows), "t3_ablation", "Ablations (mean ± std over seeds; Wilcoxon signed-rank on per-chip IoU vs FULL).")

    # ---- T4 calibration
    rows = []
    for rid in ["FULL", "NO_F5", "NO_F3", "F3_UNIFORM", "FULL_R34", "UNET_R34_SUP", "SEGFORMER_B0"]:
        g = df[df.run_id == rid]
        if g.empty:
            continue
        r = {"Run": rid, "T": pm(g.temperature, 3)}
        for s in ("test", "bolivia"):
            r[f"{s} ECE raw (%)"] = pm(g.get(f"{s}_ece_raw", pd.Series(dtype=float)), 2, 100)
            r[f"{s} ECE cal (%)"] = pm(g.get(f"{s}_ece_cal", pd.Series(dtype=float)), 2, 100)
            r[f"{s} MC AUROC"] = ("n/a (no dropout)" if rid == "NO_F5"
                                  else pm(g.get(f"{s}_mc_auroc", pd.Series(dtype=float)), 3))
        rows.append(r)
    save(pd.DataFrame(rows), "t4_calibration", "Calibration: ECE before/after temperature scaling and MC-dropout error-detection AUROC.")

    # ---- T5 compression
    comp = OUT / "compression.csv"
    if comp.exists():
        c = pd.read_csv(comp)
        cols = ["precision", "file_mb", "test_water_iou", "bolivia_water_iou", "test_ece", "lat_med_ms_1thr",
                "lat_p90_ms_1thr", "lat_med_ms_allthr", "lat_p90_ms_allthr"]
        nice = pd.DataFrame({"Precision": c.precision, "Size (MB)": c.file_mb.map("{:.1f}".format),
                             "Test IoU": c.test_water_iou.map("{:.4f}".format),
                             "Bolivia IoU": c.bolivia_water_iou.map("{:.4f}".format),
                             "Test ECE (%)": (100 * c.test_ece).map("{:.2f}".format),
                             "1 core: median / p90 (ms)": [f"{a:.0f} / {b:.0f}" for a, b in
                                                           zip(c.lat_med_ms_1thr, c.lat_p90_ms_1thr)],
                             "All cores: median / p90 (ms)": [f"{a:.0f} / {b:.0f}" for a, b in
                                                              zip(c.lat_med_ms_allthr, c.lat_p90_ms_allthr)]})
        save(c[[k for k in cols if k in c]].round(4), "t5_compression",
             "Deployed student as FP32 / FP16 / INT8 ONNX on CPU (one 512 x 512 chip).", nice)

    # ---- T7 label efficiency (FULL vs NO_F3 with 25 / 50 / 100 % of the hand-labelled train chips)
    rows = []
    for frac, tag in ((0.25, "_frac25"), (0.5, "_frac50"), (1.0, "")):
        r = {"Hand chips used": f"{int(round(frac * 252))} ({int(frac * 100)}%)"}
        means = {}
        for rid in ("NO_F3", "FULL"):
            g = df[df.run_id == f"{rid}{tag}"]
            for s in ("test", "bolivia"):
                r[f"{rid} {s}"] = pm(g[f"{s}_water_iou"]) if len(g) else "TBD"
                means[(rid, s)] = g[f"{s}_water_iou"].mean() if len(g) else np.nan
        for s in ("test", "bolivia"):
            d = means[("FULL", s)] - means[("NO_F3", s)]
            r[f"KD gain {s} (pts)"] = f"{100 * d:+.2f}" if np.isfinite(d) else "TBD"
        rows.append(r)
    if any(df.run_id.astype(str).str.contains("_frac")):
        save(pd.DataFrame(rows), "t7_label_efficiency", "Label efficiency: distillation gain when hand labels are scarce.")

    # ---- T6 hyper-parameters + hardware
    cfg = load_config(ROOT / "configs" / "experiments" / "FULL.yaml")
    env = {}
    ej = sorted(RUNS.glob("FULL_seed*/env.json"))
    if ej:
        env = json.loads(ej[0].read_text())
    hp = [("Student", f"U-Net, {cfg['model']['encoder']}"), ("Input", "VV, VH, VV−VH (dB), train-split clip + z-score"),
          ("Optimiser", f"AdamW, lr enc {cfg['train']['lr_encoder']} / dec {cfg['train']['lr_decoder']}, wd {cfg['train']['weight_decay']}"),
          ("Schedule", f"{cfg['train']['warmup_epochs']}-epoch warm-up + cosine to {cfg['train']['min_lr']}"),
          ("Epochs / patience", f"{cfg['train']['epochs']} / {cfg['train']['patience']}"),
          ("Batch / crop", f"{cfg['train']['batch_size']} (half weak when KD) / {cfg['train']['crop']}"),
          ("KD λ / τ / γ", f"{cfg['kd']['lambda']} / {cfg['kd']['tau']} / {cfg['kd']['gamma']}"),
          ("Cloud term", cfg["kd"].get("cloud_calibration", "none")),
          ("Focal α / γ", f"{cfg['loss']['focal_alpha']} / {cfg['loss']['focal_gamma']}"),
          ("Dropout (F5) / MC samples", f"{cfg['model']['dropout']} / {cfg['eval']['mc_samples']}"),
          ("Weak chips", "1000 (leakage-filtered, stratified)"),
          ("GPU", env.get("gpu", "TBD")), ("PyTorch / CUDA", f"{env.get('torch', 'TBD')} / {env.get('cuda', 'TBD')}"),
          ("smp / timm", f"{env.get('segmentation_models_pytorch', 'TBD')} / {env.get('timm', 'TBD')}")]
    save(pd.DataFrame(hp, columns=["Setting", "Value"]), "t6_hparams", "Hyper-parameters and software/hardware.")
    paper_followups(df)
    for f in sorted(OUT.glob("t*.csv")):
        print(f"\n== {f.name}\n" + pd.read_csv(f).to_string(index=False))


if __name__ == "__main__":
    main()
