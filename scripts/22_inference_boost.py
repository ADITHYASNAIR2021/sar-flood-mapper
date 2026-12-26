"""Follow-up Tier 1: inference-time boosts for trained runs (no retraining).

For each family (all its seeds) and each split, water probabilities are computed with each seed's own temperature:
  single        one seed, one view                      (mean ± std over seeds; = the logged runs)
  tta           one seed, mean over D4 views            (mean ± std over seeds)
  ens           mean of all seeds, one view
  ens_tta       mean of all seeds and views
  ens_tta_thr   ens_tta with the decision threshold tuned on VALIDATION (grid 0.30-0.70)
Writes results/tables/t8_inference.csv and per-chip IoU (results/inference_boost/) for paired tests, and
t8_kd_effect.csv: Wilcoxon signed-rank on per-chip IoU of ens_tta for each --compare pair.

    python scripts/22_inference_boost.py --families FULL NO_F3 FULL_WEAK4K --compare FULL:NO_F3
"""
from __future__ import annotations

import argparse

import _common  # noqa: F401
import numpy as np
import pandas as pd
import torch
from scipy.stats import wilcoxon

from floodkd.ensemble import tune_threshold, tta_prob
from floodkd.evaluation import evaluate_predictions
from floodkd.train_loop import build_datasets, load_trained
from floodkd.utils import ROOT, load_json

SPLITS = ("valid", "test", "bolivia")
OUT = ROOT / "results" / "inference_boost"


@torch.no_grad()
def family_probs(fam: str, seeds: list[int], views: int, dev: torch.device):
    """Per seed: {split: [prob (H,W)]} for 1 view and for ``views`` views; plus labels / s1 / ids per split."""
    runs = [ROOT / "runs" / f"{fam}_seed{s}" for s in seeds if (ROOT / "runs" / f"{fam}_seed{s}" / "best.pt").exists()]
    if not runs:
        return None
    _, cfg = load_trained(runs[0], "cpu")
    ds = build_datasets(cfg, SPLITS)
    meta = {s: ([it["label"] for it in ds[s].items], [it["s1"].astype(np.float32) for it in ds[s].items], ds[s].ids)
            for s in SPLITS}
    one, many = [], []
    for rd in runs:
        model, _ = load_trained(rd, dev)
        T = float(load_json(rd / "temperature.json")["temperature"])
        p1, pv = {}, {}
        for s in SPLITS:
            p1[s], pv[s] = [], []
            for i in range(len(ds[s])):
                x = ds[s][i]["x"][None].to(dev)
                p1[s].append(tta_prob(model, x, T, 1)[0].cpu().numpy())
                pv[s].append(tta_prob(model, x, T, views)[0].cpu().numpy())
        one.append(p1)
        many.append(pv)
        del model
        torch.cuda.empty_cache()
    return [r.name for r in runs], meta, one, many


def metrics(probs, meta, thr: float = 0.5, n_boot: int = 0) -> dict:
    labels, s1s, ids = meta
    res, chips = evaluate_predictions(probs, labels, s1s, ids, thr, 15, n_boot)
    return {"iou": res["water_iou"], "ece": res["ece"], "lo": res.get("iou_ci_lo"), "hi": res.get("iou_ci_hi"),
            "chips": chips[["chip_id", "iou"]]}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--families", nargs="+", required=True)
    ap.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    ap.add_argument("--views", type=int, default=8)
    ap.add_argument("--compare", nargs="*", default=[], help="A:B pairs for paired tests of ens_tta")
    args = ap.parse_args()
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    OUT.mkdir(parents=True, exist_ok=True)
    tab = ROOT / "results" / "tables" / "t8_inference.csv"
    old = pd.read_csv(tab) if tab.exists() else pd.DataFrame()
    rows = []
    for fam in args.families:
        got = family_probs(fam, args.seeds, args.views, dev)
        if got is None:
            print(f"skip {fam}: no runs")
            continue
        names, meta, one, many = got
        n = len(names)

        def avg(lst, s):
            return [np.mean([m[s][i] for m in lst], 0) for i in range(len(lst[0][s]))]

        variants = {
            "single": [{s: metrics(p[s], meta[s]) for s in SPLITS} for p in one],
            "tta": [{s: metrics(p[s], meta[s]) for s in SPLITS} for p in many],
            "ens": [{s: metrics(avg(one, s), meta[s]) for s in SPLITS}],
            "ens_tta": [{s: metrics(avg(many, s), meta[s], n_boot=1000 if s != "valid" else 0) for s in SPLITS}],
        }
        ens_tta = {s: avg(many, s) for s in SPLITS}
        thr, _ = tune_threshold(ens_tta["valid"], meta["valid"][0], meta["valid"][1])
        variants["ens_tta_thr"] = [{s: metrics(ens_tta[s], meta[s], thr, 1000 if s != "valid" else 0) for s in SPLITS}]
        for name, lst in variants.items():
            r = {"Family": fam, "Variant": name, "Seeds": n, "Views": args.views if "tta" in name else 1,
                 "Threshold": thr if name == "ens_tta_thr" else 0.5}
            for s in SPLITS:
                v = np.array([m[s]["iou"] for m in lst])
                r[f"{s}_iou"] = v.mean()
                r[f"{s}_iou_std"] = v.std() if len(v) > 1 else np.nan
                if s != "valid" and len(lst) == 1:
                    r[f"{s}_ci"] = f"[{lst[0][s]['lo']:.3f}, {lst[0][s]['hi']:.3f}]"
            r["test_ece"] = np.mean([m["test"]["ece"] for m in lst])
            rows.append(r)
            if name in ("ens_tta", "ens_tta_thr"):
                for s in ("test", "bolivia"):
                    lst[0][s]["chips"].to_csv(OUT / f"{fam}_{name}_{s}.csv", index=False)
            print(f"{fam:16s} {name:12s} valid {r['valid_iou']:.4f} test {r['test_iou']:.4f} "
                  f"bolivia {r['bolivia_iou']:.4f}" + (f" (thr {thr:.2f})" if name == "ens_tta_thr" else ""), flush=True)
        del one, many
    new = pd.DataFrame(rows)
    if len(old):
        old = old[~old.Family.isin(new.Family.unique())]
    pd.concat([old, new], ignore_index=True).to_csv(tab, index=False)

    cmp_rows = []
    for pair in args.compare:
        a, b = pair.split(":")
        for s in ("test", "bolivia"):
            fa, fb = OUT / f"{a}_ens_tta_{s}.csv", OUT / f"{b}_ens_tta_{s}.csv"
            if not (fa.exists() and fb.exists()):
                continue
            ca, cb = pd.read_csv(fa).set_index("chip_id").iou, pd.read_csv(fb).set_index("chip_id").iou
            j = ca.index.intersection(cb.index)
            d = (ca[j] - cb[j]).to_numpy()
            cmp_rows.append({"A": a, "B": b, "split": s, "chips": len(j), "mean chip IoU diff (pts)": 100 * d.mean(),
                             "A wins": int((d > 0).sum()), "p (Wilcoxon)": wilcoxon(d).pvalue if np.any(d) else 1.0})
    if cmp_rows:
        cf = ROOT / "results" / "tables" / "t8_paired.csv"
        oldc = pd.read_csv(cf) if cf.exists() else pd.DataFrame()
        newc = pd.DataFrame(cmp_rows)
        if len(oldc):
            key = set(zip(newc.A, newc.B))
            oldc = oldc[[(x, y) not in key for x, y in zip(oldc.A, oldc.B)]]
        pd.concat([oldc, newc], ignore_index=True).to_csv(cf, index=False)
        print(newc.to_string(index=False))


if __name__ == "__main__":
    main()
