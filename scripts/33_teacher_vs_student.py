"""One table for the whole project: teacher (Prithvi, optical) vs student (radar) vs the same student without a teacher,
on the benchmark test split, on Bolivia and on every flood box after 2019.

    python scripts/33_teacher_vs_student.py

Reads results/tables/t9_external.csv (24_external_case_study.py: teacher, shipped INT8 student, VV threshold),
t12_runs_external.csv (29_runs_external.py: every trained run on the same boxes) and results/all_runs.csv (benchmark
splits). Only the shipped INT8 model is run here, on the 105 benchmark chips, to get its precision and recall; its IoU
must equal the logged one in compression.csv.
Writes t15_teacher_student.csv / .md (scores of the deployed pair) and t16_kd_gain.csv / .md (does the teacher help the
student: same recipe, same number of optimiser steps, 3 seeds, with and without distillation) and t17_flood_tests.csv
(paired Wilcoxon tests over the floods; one value per flood = mean of 3 seeds; Holm correction over the rows).
"""
from __future__ import annotations

import _common  # noqa: F401
import numpy as np
import pandas as pd

from floodkd.utils import ROOT

TAB = ROOT / "results" / "tables"
# name -> (without teacher, with teacher); both sides of a pair have the same number of optimiser steps
PAIRS = {"1x steps, 1,000 weak chips": ("NO_F3", "FULL"), "4x steps, 1,000 weak chips": ("NO_F3_S4", "FULL_S4"),
         "4x steps, 3,993 weak chips": ("NO_F3_S4", "FULL_WEAK4K_S4")}


def f1(iou):
    return 2 * iou / (1 + iou)


def int8_benchmark() -> dict[str, dict]:
    import onnxruntime as ort

    from floodkd.evaluation import evaluate_predictions
    from floodkd.train_loop import build_datasets
    from floodkd.utils import load_config, load_json

    d = ROOT / "models" / "onnx"
    ds = build_datasets(load_config(ROOT / "runs" / load_json(d / "export_info.json")["run"] / "config.yaml"), ("test", "bolivia"))
    sess = ort.InferenceSession(str(d / "student_int8.onnx"), providers=["CPUExecutionProvider"])
    logged = pd.read_csv(TAB / "compression.csv").set_index("precision").loc["INT8"]
    out = {}
    for split in ("test", "bolivia"):
        items = ds[split].items
        prob = [1 / (1 + np.exp(-sess.run(None, {"sar": ds[split][i]["x"][None].numpy()})[0][0, 0])) for i in range(len(items))]
        out[split], _ = evaluate_predictions(prob, [i["label"] for i in items], [i["s1"] for i in items], ds[split].ids, n_boot=0)
        if abs(out[split]["water_iou"] - logged[f"{split}_water_iou"]) > 1e-3:
            raise SystemExit(f"INT8 {split} IoU {out[split]['water_iou']:.4f} differs from the logged value")
    return out


def deployed() -> pd.DataFrame:
    """Teacher and shipped student, IoU / F1 / precision / recall on every test set."""
    runs = pd.read_csv(ROOT / "results" / "all_runs.csv")
    t, s = runs[runs.run_dir == "TEACHER_S2"].iloc[0], int8_benchmark()
    rows = []
    for split, label in (("test", "Sen1Floods11 test (90 chips)"), ("bolivia", "Bolivia, unseen event (15 chips)")):
        rows.append({"group": "benchmark", "data": label, "reference": "expert labels",
                     "teacher_iou": t[f"{split}_water_iou"], "teacher_precision": t[f"{split}_precision"],
                     "teacher_recall": t[f"{split}_recall"], "student_iou": s[split]["water_iou"],
                     "student_precision": s[split]["precision"], "student_recall": s[split]["recall"]})
    for r in pd.read_csv(TAB / "t9_external.csv").itertuples():
        d = {"group": r.set, "data": f"{r.place} ({r.flood_s1})", "reference": "Sentinel-2 index"}
        for who in ("teacher", "student"):
            d |= {f"{who}_{k}": getattr(r, f"{who}_{k}") for k in ("iou", "precision", "recall")}
        rows.append(d | {"vv_threshold_iou": r.vv_threshold_iou, "clear_pct": r.clear_pct,
                         "teacher_iou_strict": r.teacher_iou_excl_normal_water,
                         "student_iou_strict": r.student_iou_excl_normal_water})
    d = pd.DataFrame(rows)
    for who in ("teacher", "student"):
        d[f"{who}_f1"] = f1(d[f"{who}_iou"])
    d["student_minus_teacher"] = d.student_iou - d.teacher_iou
    return d


def kd_gain() -> pd.DataFrame:
    """IoU with minus without distillation, mean over 3 seeds, for each budget and each data set."""
    ext = pd.read_csv(TAB / "t12_runs_external.csv")
    ext = ext[ext.kind == "flood"][["run", "box", "iou"]].rename(columns={"box": "data"})
    allr = pd.read_csv(ROOT / "results" / "all_runs.csv")
    ben = [pd.DataFrame({"run": allr.run_dir, "data": s, "iou": allr[f"{s}_water_iou"]}) for s in ("test", "bolivia")]
    long = pd.concat([*ben, ext], ignore_index=True)
    long["family"] = long.run.str.replace(r"_seed\d+$", "", regex=True)
    order = ["test", "bolivia", *ext.data.drop_duplicates()]
    rows = []
    for budget, (no, yes) in PAIRS.items():
        for data in order:
            a, b = (long[(long.family == f) & (long.data == data)].sort_values("run").iou.to_numpy() for f in (no, yes))
            if len(a) != 3 or len(b) != 3:
                raise SystemExit(f"{no} / {yes} on {data}: need 3 seeds each, have {len(a)} / {len(b)}")
            g = b - a
            rows.append({"budget": budget, "data": data, "without_teacher": a.mean(), "without_std": a.std(ddof=1),
                         "with_teacher": b.mean(), "with_std": b.std(ddof=1), "gain_points": 100 * g.mean(),
                         "seeds_better": int((g > 0).sum())})
    return pd.DataFrame(rows)


def flood_tests() -> pd.DataFrame:
    from scipy.stats import wilcoxon

    e = pd.read_csv(TAB / "t12_runs_external.csv")
    e = e[e.kind == "flood"].assign(family=lambda x: x.run.str.replace(r"_seed\d+$", "", regex=True))
    p = e.pivot_table(index="box", columns="family", values="iou", sort=False)
    rows = []
    for a, b, q in (("NO_F3", "FULL", "teacher, 1x steps"), ("NO_F3_S4", "FULL_S4", "teacher, 4x steps"),
                    ("NO_F3_S4", "FULL_WEAK4K_S4", "teacher, 4x steps, 3,993 chips"),
                    ("NO_F3", "NO_F3_S4", "4x steps, no teacher"), ("FULL", "FULL_S4", "4x steps, with teacher"),
                    ("FULL", "FULL_WEAK4K_S8", "shipped recipe against the simple one")):
        g = 100 * (p[b] - p[a])
        rows.append({"question": q, "from": a, "to": b, "mean_from": p[a].mean(), "mean_to": p[b].mean(),
                     "gain_points": g.mean(), "median_points": g.median(), "floods_better": int((g > 0).sum()),
                     "floods": len(g), "p_wilcoxon": wilcoxon(g).pvalue})
    d = pd.DataFrame(rows)
    o = d.p_wilcoxon.sort_values()
    d["p_holm"] = (o * np.arange(len(o), 0, -1)).cummax().clip(upper=1).reindex(d.index)
    return d


def main() -> None:
    d, k = deployed(), kd_gain()
    d.to_csv(TAB / "t15_teacher_student.csv", index=False)
    k.to_csv(TAB / "t16_kd_gain.csv", index=False)

    def v(x) -> str:
        return "–" if pd.isna(x) else f"{x:.3f}"

    head = ["Test data", "Teacher IoU", "Student IoU", "Teacher F1", "Student F1", "Teacher P / R", "Student P / R", "Better"]
    md = ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    for r in d.itertuples():
        best = "no score (cloud)" if pd.isna(r.student_iou) else ("student" if r.student_minus_teacher > 0 else "teacher")
        md.append(f"| {r.data} | {v(r.teacher_iou)} | {v(r.student_iou)} | {v(r.teacher_f1)} | {v(r.student_f1)} | "
                  f"{v(r.teacher_precision)} / {v(r.teacher_recall)} | {v(r.student_precision)} / {v(r.student_recall)} | {best} |")
    for name, g in d[d.group != "benchmark"].dropna(subset=["student_iou"]).groupby("group", sort=False):
        md.append(f"| **Mean, {name} ({len(g)})** | **{v(g.teacher_iou.mean())}** | **{v(g.student_iou.mean())}** | "
                  f"{v(g.teacher_f1.mean())} | {v(g.student_f1.mean())} | {v(g.teacher_precision.mean())} / "
                  f"{v(g.teacher_recall.mean())} | {v(g.student_precision.mean())} / {v(g.student_recall.mean())} | |")
    e = d[d.group != "benchmark"].dropna(subset=["student_iou"])
    md.append(f"| **Mean, all floods ({len(e)})** | **{v(e.teacher_iou.mean())}** | **{v(e.student_iou.mean())}** | "
              f"{v(e.teacher_f1.mean())} | {v(e.student_f1.mean())} | {v(e.teacher_precision.mean())} / "
              f"{v(e.teacher_recall.mean())} | {v(e.student_precision.mean())} / {v(e.student_recall.mean())} | "
              f"teacher at {int((e.student_minus_teacher < 0).sum())} of {len(e)} |")
    (TAB / "t15_teacher_student.md").write_text("\n".join(md) + "\n", encoding="utf-8")

    md = ["| Test data | " + " | ".join(PAIRS) + " |", "|---|" + "---|" * len(PAIRS)]
    for data in k.data.drop_duplicates():
        cells = [k[(k.data == data) & (k.budget == b)].iloc[0] for b in PAIRS]
        md.append(f"| {data} | " + " | ".join(f"{c.without_teacher:.3f} → {c.with_teacher:.3f} (**{c.gain_points:+.1f}**, "
                                              f"{c.seeds_better}/3)" for c in cells) + " |")
    (TAB / "t16_kd_gain.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print((TAB / "t15_teacher_student.md").read_text(encoding="utf-8"))
    print((TAB / "t16_kd_gain.md").read_text(encoding="utf-8"))
    t = flood_tests()
    t.to_csv(TAB / "t17_flood_tests.csv", index=False)
    print(t.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
