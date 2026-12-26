"""Package the deployable app: model artifacts, sample chips, and a metrics card measured through the app's
own inference code (app/floodmap.py), so the demo only displays numbers it actually achieves.

    python scripts/19_package_app.py [--onnx models/app_radar] [--optical models/app_optical]

-> app/model/{student_int8.onnx, student_features_int8.onnx, head.npz, stats.json, card.json, case_studies.json}
   and, when the photo model was exported, {optical.onnx, stats_s2.json, fusion.json}
-> app/samples/*.tif (5 Sen1Floods11 S1Hand chips from test + Bolivia) + ATTRIBUTION.md
"""
from __future__ import annotations

import argparse
import shutil
import sys

import _common  # noqa: F401
import numpy as np

from floodkd.evaluation import evaluate_predictions
from floodkd.io import event_of, hand_path, load_splits
from floodkd.utils import ROOT, load_json, save_json

SAMPLE_EVENTS = [("test", "India"), ("test", "USA"), ("test", "Paraguay"), ("bolivia", "Bolivia"), ("test", "Spain")]


def reference_scores(radar: str | None) -> dict:
    """Logged scores the app shows beside its own: the optical teacher and the no-flood sites (radar model ``radar``)."""
    import pandas as pd

    out: dict = {}
    t = ROOT / "runs" / "TEACHER_S2" / "final_metrics.json"
    if t.exists():
        m = load_json(t)
        out["teacher"] = {s: {k: m[s][k] for k in ("water_iou", "f1", "accuracy")} for s in ("test", "bolivia")}
    runs, places = (ROOT / "results" / "tables" / f for f in ("t12_runs_external.csv", "t11_stress.csv"))
    if runs.exists() and places.exists():
        d, names = pd.read_csv(runs), pd.read_csv(places).set_index("site").place
        d = d[(d.run == radar) & (d.kind == "stress")]
        photo = ROOT / "results" / "tables" / "t21_photo_lookalikes.csv"
        both = pd.read_csv(photo).set_index("site").app_false_pct.to_dict() if photo.exists() else {}
        out["false_water_pct"] = {names[r.box]: {"radar": float(r.false_alarm_pct_of_dry_land), "both": both.get(r.box)}
                                  for r in d.itertuples()}
    return out


def final_floods(card: dict, radar: str | None, optical: str | None, mdir) -> None:
    """Scores of the held-out floods (results/tables/t20_final_floods.csv) for the shipped pair of models."""
    import pandas as pd

    f = ROOT / "results" / "tables" / "t20_final_floods.csv"
    if not f.exists():
        return
    d = pd.read_csv(f)
    d = d[(d.radar_run == radar) & (d.optical_run == optical)]
    if len(d):
        card["final_floods"] = {"n": len(d), "n_over_75": int((d.app_iou > 0.75).sum())} | {
            k: {q: float(d[f"{c}_{q}"].mean()) for q in ("iou", "accuracy")}
            for k, c in (("both", "app"), ("radar", "radar"), ("teacher", "teacher"), ("threshold", "vv_threshold"))}
        save_json([{"place": r.place, "landscape": r.landscape, "date": r.flood_s1, "radar": r.radar_iou, "both": r.app_iou,
                    "both_accuracy": r.app_accuracy} for r in d.itertuples()], mdir / "case_studies.json")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--onnx", default="models/app_radar")
    ap.add_argument("--optical", default="models/app_optical", help="photo model; skipped when the folder is missing")
    args = ap.parse_args()
    opt = ROOT / args.optical
    src = ROOT / args.onnx
    if not (src / "student_int8.onnx").exists():  # e.g. the Colab notebook: package the model of the compression study
        src = ROOT / "models" / "onnx"
    app = ROOT / "app"
    mdir, sdir = app / "model", app / "samples"
    mdir.mkdir(parents=True, exist_ok=True)
    sdir.mkdir(parents=True, exist_ok=True)
    for f in ("student_int8.onnx", "student_features_int8.onnx", "head.npz", "stats.json"):
        if (src / f).exists():
            shutil.copy2(src / f, mdir / f)
            print("copied", f)
    opt_run = opt_kind = None
    if (opt / "student_int8.onnx").exists():
        opt_run = load_json(opt / "export_info.json")["run"]
        # INT8 only when it costs at most 2 validation points (spec 15.2); FP16 keeps the full score (D45)
        q8 = load_json(opt / "quant_info.json")
        lost = next(a["drop"] for a in q8["attempts"] if a["variant"] == q8["chosen"])
        opt_kind = "INT8" if lost <= 0.02 else "FP16"
        shutil.copy2(opt / f"student_{opt_kind.lower()}.onnx", mdir / "optical.onnx")
        shutil.copy2(opt / "stats.json", mdir / "stats_s2.json")
        save_json({"w": load_json(ROOT / "results" / "fusion_rule.json")["w"], "run": opt_run}, mdir / "fusion.json")
        print("copied the photo model", opt_run, opt_kind, f"(INT8 would lose {100 * lost:.2f} points)")

    splits = load_splits(ROOT / "data" / "splits")
    rep = {r["chip_id"]: r for r in __import__("pandas").read_csv(ROOT / "results" / "data_report.csv").to_dict("records")}
    for old in [*sdir.glob("*_S1Hand.tif"), *sdir.glob("labels/*_LabelHand.tif")]:  # new_* / stress_* kept
        old.unlink()
    attr = sdir / "ATTRIBUTION.md"
    extra = attr.read_text(encoding="utf-8").split("## New-flood", 1) if attr.exists() else [""]
    extra = ("\n## New-flood" + extra[1]) if len(extra) == 2 else ""
    chosen = []
    for split, ev in SAMPLE_EVENTS:
        cands = sorted([c for c in splits[split] if event_of(c) == ev],
                       key=lambda c: -rep[c]["water_pct_of_labelled"])
        if cands:
            c = cands[min(2, len(cands) - 1)]
            shutil.copy2(hand_path(ROOT / "data" / "raw", c, "S1Hand"), sdir / f"{c}_S1Hand.tif")
            (sdir / "labels").mkdir(exist_ok=True)  # expert map shown beside the model's map in the app gallery
            shutil.copy2(hand_path(ROOT / "data" / "raw", c, "LabelHand"), sdir / "labels" / f"{c}_LabelHand.tif")
            chosen.append((split, c))
    (sdir / "ATTRIBUTION.md").write_text(
        "# Sample chips\n\nSentinel-1 chips from **Sen1Floods11** (Bonafilia, Tellman, Anderson, Issenberg, "
        "CVPR Workshops 2020), hand-labelled test / Bolivia splits. Contains modified Copernicus Sentinel data "
        "(2016–2019). Redistributed here only as 5 demonstration chips for non-commercial research and education, "
        "with attribution. Chips: " + ", ".join(c for _, c in chosen) + "\n" + extra, encoding="utf-8")

    sys.path.insert(0, str(app))
    from floodmap import FloodMapper  # noqa: E402

    fm = FloodMapper(mdir)
    metrics, both = {}, {}
    for split, photo in (("test", False), ("bolivia", False), ("test", True), ("bolivia", True)):
        if photo and fm.opt is None:
            continue
        probs, labels, s1s = [], [], []
        for c in splits[split]:
            z = np.load(ROOT / "data" / "processed" / split / f"{c}.npz")
            s1 = z["s1"].astype(np.float32)
            look = None
            if photo:  # Sen1Floods11 has no class band: every pixel with data counts as clear (SCL 4)
                s2 = np.load(ROOT / "data" / "processed_s2" / split / f"{c}.npz")["s1"].astype(np.float32) * 1e4
                look = np.concatenate([s2, np.where(np.isfinite(s2).all(0), 4.0, np.nan)[None].astype(np.float32)])
            probs.append(fm.predict(s1, None, mc_samples=0, optical=look).prob)
            labels.append(z["label"])
            s1s.append(s1)
        res, _ = evaluate_predictions(probs, labels, s1s, splits[split], n_boot=0)
        (both if photo else metrics)[split] = {k: res[k] for k in ("water_iou", "f1", "ece", "accuracy")}
        print(split, "radar + photo" if photo else "radar", res["water_iou"])
    info = load_json(src / "export_info.json") if (src / "export_info.json").exists() else {}
    q = load_json(src / "quant_info.json") if (src / "quant_info.json").exists() else {}
    refs = reference_scores(info.get("run"))
    final_floods(refs, info.get("run"), opt_run, mdir)
    save_json({"metrics": metrics, "metrics_photo": both, **refs, "optical_run": opt_run, "optical_precision": opt_kind,
               "run": info.get("run"), "temperature": info.get("temperature_folded"),
               "quantization": q.get("chosen"),
               "note": f"run {info.get('run')}, INT8 {q.get('chosen')}, scored through app/floodmap.py"},
              mdir / "card.json")
    print("-> app/model, app/samples")


if __name__ == "__main__":
    main()
