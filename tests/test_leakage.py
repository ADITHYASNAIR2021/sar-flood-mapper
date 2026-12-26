from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from floodkd.io import load_splits

ROOT = Path(__file__).resolve().parents[1]
SPLITS = ROOT / "data" / "splits"
WEAK = SPLITS / "weak_selected.csv"
HELD_BOUNDS = ROOT / "tests" / "fixtures" / "heldout_bounds.csv"


def _splits():
    d = SPLITS if (SPLITS / "flood_train_data.csv").exists() else ROOT / "tests" / "fixtures" / "splits"
    return load_splits(d)


def test_no_split_overlap():
    s = _splits()
    names = list(s)
    for i, a in enumerate(names):
        for b in names[i + 1:]:
            assert not set(s[a]) & set(s[b]), f"{a} and {b} share ids"


@pytest.mark.skipif(not WEAK.exists(), reason="weak_selected.csv not generated yet")
def test_weak_has_no_bolivia_and_no_heldout_ids():
    w = pd.read_csv(WEAK)
    assert not (w.event == "Bolivia").any()
    s = _splits()
    held = set(s["valid"]) | set(s["test"]) | set(s["bolivia"])
    assert not set(w.chip_id) & held


@pytest.mark.skipif(not (WEAK.exists() and HELD_BOUNDS.exists()), reason="bounds fixtures missing")
def test_weak_no_footprint_overlap():
    w = pd.read_csv(WEAK)[["minx", "miny", "maxx", "maxy"]].to_numpy()
    h = pd.read_csv(HELD_BOUNDS)[["minx", "miny", "maxx", "maxy"]].to_numpy()
    for b in w:
        inter = ~((b[2] <= h[:, 0]) | (b[0] >= h[:, 2]) | (b[3] <= h[:, 1]) | (b[1] >= h[:, 3]))
        assert not inter.any()
    assert len(w) > 0 and np.isfinite(w).all()
