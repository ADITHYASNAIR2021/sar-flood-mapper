"""Raster reading and chip-id / split parsing for Sen1Floods11."""
from __future__ import annotations

import re
from pathlib import Path

import numpy as np

HAND_SUFFIXES = ("S1Hand", "S2Hand", "LabelHand", "S1OtsuLabelHand", "JRCWaterHand")
WEAK_SUFFIXES = ("S1Weak", "S2Weak", "S1OtsuLabelWeak", "S2IndexLabelWeak")
_ID_RE = re.compile(
    r"^(?P<id>.+?)_(" + "|".join(HAND_SUFFIXES + WEAK_SUFFIXES) + r")\.tif$"
)
SPLITS = ("train", "valid", "test", "bolivia")
SPLIT_FILES = {
    "train": "flood_train_data.csv",
    "valid": "flood_valid_data.csv",
    "test": "flood_test_data.csv",
    "bolivia": "flood_bolivia_data.csv",
}


def chip_id(filename: str) -> str | None:
    """Return canonical chip id ``{Event}_{ChipID}`` from a Sen1Floods11 filename, else None.

    >>> chip_id("USA_778194_LabelHand.tif")
    'USA_778194'
    """
    m = _ID_RE.match(Path(filename.strip()).name)
    return m.group("id") if m else None


def event_of(cid: str) -> str:
    """Event name of a chip id (text before the last underscore), e.g. 'Sri-Lanka_12345' -> 'Sri-Lanka'."""
    return cid.rsplit("_", 1)[0]


def parse_split_file(path: str | Path) -> list[str]:
    """Parse a split CSV defensively: any column may hold a filename; return unique ids in file order."""
    ids: list[str] = []
    seen: set[str] = set()
    for line in Path(path).read_text().splitlines():
        for cell in line.split(","):
            cid = chip_id(cell)
            if cid and cid not in seen:
                seen.add(cid)
                ids.append(cid)
    return ids


def load_splits(split_dir: str | Path) -> dict[str, list[str]]:
    """Return {split: [chip ids]} for the four official hand-labelled splits."""
    d = Path(split_dir)
    return {s: parse_split_file(d / f) for s, f in SPLIT_FILES.items()}


def hand_path(raw_root: str | Path, cid: str, kind: str) -> Path:
    """Path of a hand-labelled raster, e.g. kind='S1Hand'."""
    return Path(raw_root) / "HandLabeled" / kind / f"{cid}_{kind}.tif"


def weak_path(raw_root: str | Path, cid: str, kind: str) -> Path:
    """Path of a weakly-labelled raster, e.g. kind='S1Weak'."""
    return Path(raw_root) / "WeaklyLabeled" / kind / f"{cid}_{kind}.tif"


def read_raster(path: str | Path) -> np.ndarray:
    """Read all bands as an array (bands, H, W) with the file's own dtype."""
    import rasterio

    with rasterio.open(path) as src:
        return src.read()


def read_s1(path: str | Path) -> np.ndarray:
    """Read Sentinel-1 VV/VH dB as float32 (2, H, W); non-finite stays NaN."""
    a = read_raster(path).astype(np.float32)
    a[~np.isfinite(a)] = np.nan
    return a


def read_label(path: str | Path) -> np.ndarray:
    """Read a hand label as int8 (H, W) with values in {-1, 0, 1}."""
    return read_raster(path)[0].astype(np.int8)
