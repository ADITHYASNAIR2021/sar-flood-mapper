"""Evaluate a trained run on valid / test / Bolivia (spec Section 12).

    python scripts/10_evaluate.py --run FULL_seed0 [--save-preds] [--no-mc]

Writes runs/{run}/final_metrics.json and per_chip_{split}.csv. Metrics are reported with T = 1 ("raw")
and with the fitted temperature ("cal"); the 0.5 decision threshold is unaffected by T. If the run has
F5 on, MC-dropout (20 samples) uncertainty is evaluated on test and Bolivia: AUROC of entropy for
detecting errors and a risk-coverage curve. --save-preds stores uint8 probability / entropy maps for figures.
"""
from __future__ import annotations

import argparse
import importlib.util
from pathlib import Path

import _common  # noqa: F401
import numpy as np
import torch

from floodkd.evaluation import evaluate_predictions
from floodkd.metrics import CalibrationAccumulator, auroc, risk_coverage
from floodkd.models import count_params, model_size_mb
from floodkd.train_loop import build_datasets, load_trained, predict_logits
from floodkd.uncertainty import mc_dropout_predict
from floodkd.utils import ROOT, load_json, save_json


def _load_calibrate():
    spec = importlib.util.spec_from_file_location("cal", ROOT / "scripts" / "11_calibrate.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)  # type: ignore[union-attr]
    return mod.calibrate


def sigmoid(z: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-z))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--run", required=True)
    ap.add_argument("--save-preds", action="store_true")
    ap.add_argument("--no-mc", action="store_true")
    ap.add_argument("--splits", nargs="+", default=["valid", "test", "bolivia"])
    ap.add_argument("--mc-splits", nargs="+", default=["test", "bolivia"])
    args = ap.parse_args()
    run_dir = ROOT / "runs" / args.run
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    if not (run_dir / "temperature.json").exists():
        _load_calibrate()(run_dir, dev)
    tinfo = load_json(run_dir / "temperature.json")
    T = float(tinfo["temperature"])
    model, cfg = load_trained(run_dir, dev)
    ev = cfg["eval"]
    f5 = bool(cfg["features"]["f5"])
    final = {"run_id": cfg["run_id"], "seed": cfg["seed"], "params": count_params(model),
             "size_mb": model_size_mb(model), "temperature": T, "fitted_temperature": tinfo["fitted_temperature"]}
    if (run_dir / "train_summary.json").exists():
        final.update({k: v for k, v in load_json(run_dir / "train_summary.json").items() if k.startswith("best")})

    ds_all = build_datasets(cfg, tuple(args.splits))
    for split in args.splits:
        ds = ds_all[split]
        logits = predict_logits(model, ds, dev)
        labels = [it["label"] for it in ds.items]
        s1s = [it["s1"] for it in ds.items]
        raw, chips = evaluate_predictions([sigmoid(z) for z in logits], labels, s1s, ds.ids,
                                          ev["threshold"], ev["ece_bins"], ev["bootstrap"])
        cal, _ = evaluate_predictions([sigmoid(z / T) for z in logits], labels, s1s, ds.ids,
                                      ev["threshold"], ev["ece_bins"], 0 if T == 1.0 else 10)
        res = dict(raw)
        res["ece_raw"], res["ece_cal"] = raw["ece"], cal["ece"]
        res["nll_raw"], res["nll_cal"] = raw["nll"], cal["nll"]
        res["brier_raw"], res["brier_cal"] = raw["brier"], cal["brier"]
        res["reliability_raw"], res["reliability_cal"] = raw["reliability"], cal["reliability"]
        res.pop("reliability")
        chips.to_csv(run_dir / f"per_chip_{split}.csv", index=False)

        unc_maps = None
        if f5 and not args.no_mc and split in args.mc_splits:
            unc_all, err_all, pred_all, y_all, mc_maps = [], [], [], [], []
            mc_acc = CalibrationAccumulator(ev["ece_bins"])
            tp = fp = fn = 0
            for i in range(len(ds)):
                x = ds[i]["x"][None].to(dev)
                mean, ent = mc_dropout_predict(model, x, int(ev["mc_samples"]), T)
                mean, ent = mean[0, 0].cpu().numpy(), ent[0, 0].cpu().numpy()
                y = labels[i]
                v = (y != -1) & np.isfinite(s1s[i]).all(0)
                pred = mean >= ev["threshold"]
                t = y == 1
                tp += int((pred & t & v).sum())
                fp += int((pred & ~t & v).sum())
                fn += int((~pred & t & v).sum())
                mc_acc.update(mean, t, v)
                unc_all.append(ent[v])
                err_all.append((pred != t)[v])
                pred_all.append(pred[v])
                y_all.append(t[v])
                mc_maps.append((mean, ent))
            u, e = np.concatenate(unc_all), np.concatenate(err_all)
            pr, yy = np.concatenate(pred_all), np.concatenate(y_all)
            rng = np.random.default_rng(0)
            sub = rng.choice(len(u), min(len(u), 2_000_000), replace=False)
            res["mc"] = {"water_iou": tp / max(tp + fp + fn, 1), "ece": mc_acc.ece(),
                         "auroc_unc_error": auroc(u[sub], e[sub]),
                         "mean_unc_error": float(u[e].mean()) if e.any() else None,
                         "mean_unc_correct": float(u[~e].mean()),
                         "risk_coverage": risk_coverage(u, ~e, pr, yy)}
            unc_maps = mc_maps
        final[split] = res
        msg = (f"{args.run} {split:8s} IoU {res['water_iou']:.4f} [{res['iou_ci_lo']:.3f},{res['iou_ci_hi']:.3f}] "
               f"F1 {res['f1']:.4f} ECE {res['ece_raw']:.4f}->{res['ece_cal']:.4f}")
        if "mc" in res:
            msg += f" | MC IoU {res['mc']['water_iou']:.4f} AUROC(unc,err) {res['mc']['auroc_unc_error']:.3f}"
        print(msg, flush=True)

        if args.save_preds and split in ("test", "bolivia"):
            pdir = run_dir / "preds" / split
            pdir.mkdir(parents=True, exist_ok=True)
            for i, cid in enumerate(ds.ids):
                d = {"prob": np.round(sigmoid(logits[i] / T) * 255).astype(np.uint8)}
                if unc_maps is not None:
                    d["unc"] = np.round(unc_maps[i][1] / np.log(2) * 255).clip(0, 255).astype(np.uint8)
                np.savez_compressed(pdir / f"{cid}.npz", **d)

    save_json(final, run_dir / "final_metrics.json")


if __name__ == "__main__":
    main()
