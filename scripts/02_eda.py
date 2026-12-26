"""Exploratory data analysis (spec Section 6.6) -> results/figures/eda_*.png."""
from __future__ import annotations

import _common  # noqa: F401
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from floodkd.io import event_of, hand_path, load_splits, read_label, read_raster, read_s1
from floodkd.utils import data_path, load_config
from floodkd.viz import LABEL_CMAP, OKABE, s1_gray, s2_rgb, savefig


def main() -> None:
    args = _common.base_parser(__doc__).parse_args()
    cfg = load_config(args.config, args.set)
    raw, fig_dir = data_path(cfg, "raw"), data_path(cfg, "results") / "figures"
    splits = load_splits(data_path(cfg, "splits"))

    # ---- histograms (train only)
    rng = np.random.default_rng(0)
    water = {"VV": [], "VH": []}
    land = {"VV": [], "VH": []}
    for cid in splits["train"]:
        s1, lab = read_s1(hand_path(raw, cid, "S1Hand")), read_label(hand_path(raw, cid, "LabelHand"))
        ok = np.isfinite(s1).all(0)
        for i, b in enumerate(("VV", "VH")):
            w = s1[i][ok & (lab == 1)]
            l = s1[i][ok & (lab == 0)]
            water[b].append(rng.choice(w, min(len(w), 5000), replace=False) if len(w) else w)
            land[b].append(rng.choice(l, min(len(l), 5000), replace=False) if len(l) else l)
    fig, ax = plt.subplots(1, 2, figsize=(7.2, 2.6))
    for a, b in zip(ax, ("VV", "VH")):
        bins = np.linspace(-35, 5, 81)
        a.hist(np.concatenate(land[b]), bins, density=True, alpha=0.6, color=OKABE["orange"], label="non-water")
        a.hist(np.concatenate(water[b]), bins, density=True, alpha=0.6, color=OKABE["blue"], label="water")
        a.set_xlabel(f"{b} backscatter (dB)")
        a.set_ylabel("density")
        a.legend(frameon=False)
    fig.suptitle("Sentinel-1 backscatter by class (train split)")
    savefig(fig, fig_dir / "eda_hist_backscatter.png")

    # ---- per-event water fraction and chip counts
    rep = pd.read_csv(data_path(cfg, "results") / "data_report.csv")
    cnt = rep.pivot_table(index="event", columns="split", values="chip_id", aggfunc="count", fill_value=0)
    wf = rep.groupby("event").apply(lambda d: 100 * d.n_water.sum() / max(d.n_labelled.sum(), 1))
    fig, ax = plt.subplots(1, 2, figsize=(9, 3))
    cnt[[c for c in ("train", "valid", "test", "bolivia") if c in cnt]].plot.bar(
        stacked=True, ax=ax[0], color=[OKABE["blue"], OKABE["orange"], OKABE["green"], OKABE["vermillion"]])
    ax[0].set_ylabel("chips")
    ax[0].set_title("Chips per event and split")
    wf.sort_values().plot.barh(ax=ax[1], color=OKABE["sky"])
    ax[1].set_xlabel("water % of labelled pixels")
    ax[1].set_title("Water fraction per event")
    savefig(fig, fig_dir / "eda_events.png")

    # ---- example panels
    pick = []
    for ev in ("India", "USA", "Bolivia", "Paraguay", "Ghana", "Spain"):
        cands = [c for c in rep.sort_values("water_pct_of_labelled", ascending=False).chip_id if event_of(c) == ev]
        if cands:
            pick.append(cands[len(cands) // 4])
    fig, ax = plt.subplots(len(pick), 4, figsize=(8, 2 * len(pick)))
    for r, cid in enumerate(pick):
        s1 = read_s1(hand_path(raw, cid, "S1Hand"))
        s2 = read_raster(hand_path(raw, cid, "S2Hand"))
        lab = read_label(hand_path(raw, cid, "LabelHand"))
        ims = [s1_gray(s1[0]), s1_gray(s1[1], -30, -5), s2_rgb(s2), lab]
        for c, (im, t) in enumerate(zip(ims, ["S1 VV", "S1 VH", "S2 RGB", "Label"])):
            a = ax[r, c]
            if c == 3:
                a.imshow(im, cmap=LABEL_CMAP, vmin=-1, vmax=1, interpolation="nearest")
            else:
                a.imshow(im, cmap="gray" if c < 2 else None)
            a.set_xticks([])
            a.set_yticks([])
            if r == 0:
                a.set_title(t)
        ax[r, 0].set_ylabel(cid, fontsize=7)
    savefig(fig, fig_dir / "eda_examples.png")
    print("EDA figures ->", fig_dir)


if __name__ == "__main__":
    main()
