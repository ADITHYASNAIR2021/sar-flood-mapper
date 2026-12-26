"""Cloud-mask visual check (spec Section 7.4) + reliability-weight examples.

Picks 10 TRAIN chips with the most cloud (from cached data/teacher maps), and plots
S2 RGB | cloud prob | teacher prob | teacher confidence | reliability weight w | hand label.
Also reports how much of the label's -1 (cloud/no-data) area the cloud map flags (sanity statistic).

-> results/figures/cloud_check.png, results/figures/reliability_weights.png, results/cloud_check.csv
"""
from __future__ import annotations

import _common  # noqa: F401
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from floodkd.dataset import load_teacher, reliability_weight
from floodkd.io import hand_path, load_splits, read_label, read_raster
from floodkd.utils import data_path, load_config
from floodkd.viz import LABEL_CMAP, s2_rgb, savefig


def main() -> None:
    args = _common.base_parser(__doc__, "configs/student_base.yaml").parse_args()
    cfg = load_config(args.config, args.set)
    raw, tdir = data_path(cfg, "raw"), data_path(cfg, "teacher")
    fig_dir = data_path(cfg, "results") / "figures"
    rows = []
    for cid in load_splits(data_path(cfg, "splits"))["train"]:
        t = load_teacher(tdir, cid)
        if t is None:
            continue
        lab = read_label(hand_path(raw, cid, "LabelHand"))
        cl = t["cloud"] > 0.5
        nod = lab == -1
        rows.append({"chip_id": cid, "cloud_frac": float(t["cloud"].mean()),
                     "label_nodata_frac": float(nod.mean()),
                     "cloud_flags_nodata": float((cl & nod).sum() / max(nod.sum(), 1)),
                     "cloud_on_labelled": float((cl & ~nod).sum() / max((~nod).sum(), 1)),
                     "mean_w": float(reliability_weight(t, "weighted", 1.0).mean())})
    df = pd.DataFrame(rows).sort_values("cloud_frac", ascending=False)

    # ---- label-calibrated cloud probability (TRAIN chips only): P(label == -1 | s2cloudless bin),
    # restricted to S2-valid & S1-finite pixels so that swath no-data does not count as cloud.
    nb = 20
    cnt, neg = np.zeros(nb), np.zeros(nb)
    for cid in df.chip_id:
        t = load_teacher(tdir, cid)
        lab = read_label(hand_path(raw, cid, "LabelHand"))
        s1 = np.load(data_path(cfg, "processed") / "train" / f"{cid}.npz")["s1"]
        m = t["s2_valid"] & np.isfinite(s1.astype(np.float32)).all(0)
        b = np.clip((t["cloud"][m] * nb).astype(int), 0, nb - 1)
        cnt += np.bincount(b, minlength=nb)
        neg += np.bincount(b, weights=(lab[m] == -1).astype(float), minlength=nb)
    frac = np.where(cnt > 0, neg / np.maximum(cnt, 1), np.nan)
    frac = pd.Series(frac).ffill().bfill().to_numpy()
    mono = np.maximum.accumulate(frac)  # simple isotonic (monotone non-decreasing) fit
    x = (np.arange(nb) + 0.5) / nb
    xs, ys = np.concatenate([[0.0], x, [1.0]]), np.concatenate([[mono[0]], mono, [mono[-1]]])
    from floodkd.utils import save_json

    save_json({"x": xs.tolist(), "y": ys.tolist(), "bin_count": cnt.tolist(), "raw_frac": frac.tolist(),
               "fitted_on": "train", "target": "label == -1"}, tdir.parent / "cloud_calibration.json")
    print("cloud calibration (s2cloudless bin -> P(label=-1)):")
    print(pd.DataFrame({"bin_center": x, "pixels": cnt.astype(int), "P(-1)": frac.round(3),
                        "monotone": mono.round(3)}).to_string(index=False))
    fig, a = plt.subplots(figsize=(3.4, 3))
    a.plot([0, 1], [0, 1], "k:", lw=0.8, label="identity")
    a.plot(x, frac, "o", ms=3, label="observed")
    a.plot(xs, ys, "-", label="monotone fit")
    a.set_xlabel("s2cloudless probability")
    a.set_ylabel("P(hand label = −1)")
    a.legend(frameon=False)
    savefig(fig, fig_dir / "cloud_calibration.png")
    df.to_csv(data_path(cfg, "results") / "cloud_check.csv", index=False)
    print(df.describe().T[["mean", "50%", "max"]].to_string())
    pick = df.chip_id.iloc[:10].tolist()

    titles = ["S2 RGB", "cloud prob", "teacher p(water)", "confidence c_t", "weight w", "hand label"]
    fig, ax = plt.subplots(len(pick), 6, figsize=(11, 1.9 * len(pick)))
    for r, cid in enumerate(pick):
        t = load_teacher(tdir, cid)
        s2 = read_raster(hand_path(raw, cid, "S2Hand"))
        lab = read_label(hand_path(raw, cid, "LabelHand"))
        ims = [s2_rgb(s2), t["cloud"], t["p_t"], t["c_t"], reliability_weight(t, "weighted", 1.0), lab]
        for c, im in enumerate(ims):
            a = ax[r, c]
            if c == 0:
                a.imshow(im)
            elif c == 5:
                a.imshow(im, cmap=LABEL_CMAP, vmin=-1, vmax=1, interpolation="nearest")
            else:
                a.imshow(im, cmap="magma" if c == 1 else "viridis", vmin=0, vmax=1)
            a.set_xticks([])
            a.set_yticks([])
            if r == 0:
                a.set_title(titles[c])
        ax[r, 0].set_ylabel(cid, fontsize=6)
    savefig(fig, fig_dir / "cloud_check.png")

    # reliability-weight examples for the paper (what the student listens to): 4 chips, 4 panels
    sel = df.iloc[[0, 3, len(df) // 3, len(df) // 2]].chip_id.tolist()
    fig, ax = plt.subplots(4, 4, figsize=(7.5, 7.6))
    for r, cid in enumerate(sel):
        t = load_teacher(tdir, cid)
        s2 = read_raster(hand_path(raw, cid, "S2Hand"))
        for c, (im, tt) in enumerate(zip([s2_rgb(s2), t["p_t"], 1 - t["cloud"], reliability_weight(t, "weighted", 1.0)],
                                         ["S2 RGB", "teacher p(water)", "1 - cloud", "w = c·(1-cloud)·valid"])):
            ax[r, c].imshow(im, cmap=None if c == 0 else "viridis", vmin=0, vmax=1)
            ax[r, c].set_xticks([])
            ax[r, c].set_yticks([])
            if r == 0:
                ax[r, c].set_title(tt)
    savefig(fig, fig_dir / "reliability_weights.png")
    print("->", fig_dir / "cloud_check.png")


if __name__ == "__main__":
    main()
