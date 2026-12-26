"""Plotting helpers with a consistent colour-blind-safe palette (Okabe-Ito)."""
from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.colors import ListedColormap  # noqa: E402

OKABE = {
    "black": "#000000", "orange": "#E69F00", "sky": "#56B4E9", "green": "#009E73",
    "yellow": "#F0E442", "blue": "#0072B2", "vermillion": "#D55E00", "purple": "#CC79A7", "grey": "#999999",
}
# Consistent colour per method across all figures.
METHOD_COLORS = {
    "FULL": OKABE["blue"], "NO_F1": OKABE["orange"], "NO_F2": OKABE["green"], "F3_UNIFORM": OKABE["purple"],
    "NO_F3": OKABE["vermillion"], "NO_F4": OKABE["yellow"], "NO_F5": OKABE["sky"], "FULL_R34": OKABE["black"],
    "WEAK_INDEX": OKABE["grey"], "Otsu": "#666666", "UNET_R34_SUP": "#444444", "SEGFORMER_B0": "#8c564b",
    "Teacher (S2)": "#2ca02c",
}
LABEL_CMAP = ListedColormap(["#d9d9d9", "#f7f7f7", OKABE["blue"]])  # -1 nodata, 0 land, 1 water
ERROR_CMAP = ListedColormap(["#d9d9d9", "#f7f7f7", OKABE["blue"], OKABE["vermillion"], OKABE["orange"]])
ERROR_LABELS = ["no data", "TN", "TP", "FP", "FN"]

plt.rcParams.update({"figure.dpi": 120, "savefig.dpi": 200, "font.size": 9, "axes.titlesize": 9,
                     "savefig.bbox": "tight"})


def s1_gray(db: np.ndarray, lo: float = -25.0, hi: float = 0.0) -> np.ndarray:
    a = np.clip((db - lo) / (hi - lo), 0, 1)
    return np.nan_to_num(a, nan=0.0)


def s2_rgb(s2: np.ndarray, gain: float = 3.0) -> np.ndarray:
    """True colour from a 13-band S2 L1C DN stack (B4, B3, B2)."""
    rgb = np.stack([s2[3], s2[2], s2[1]], -1).astype(np.float32) / 10000.0
    return np.clip(rgb * gain, 0, 1)


def error_map(pred: np.ndarray, y: np.ndarray, valid: np.ndarray) -> np.ndarray:
    """0 nodata, 1 TN, 2 TP, 3 FP, 4 FN."""
    e = np.zeros(y.shape, np.uint8)
    p, t = pred.astype(bool), y == 1
    e[valid & ~p & ~t] = 1
    e[valid & p & t] = 2
    e[valid & p & ~t] = 3
    e[valid & ~p & t] = 4
    return e


def savefig(fig: plt.Figure, path) -> None:
    from pathlib import Path

    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(p)
    if p.suffix == ".png":
        fig.savefig(p.with_suffix(".pdf"))
    plt.close(fig)
