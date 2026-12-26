"""Datasets for hand-labelled and weak chips plus the mixed batch sampler (spec Section 6.10).

All chips are read once from the ``data/processed`` / ``data/teacher`` caches and kept in RAM in their
compact form (S1 float16, teacher maps uint8, ~2 MB per chip), so ``num_workers=0`` is fast and
Windows-friendly and several runs fit side by side. Crops/flips are applied to the compact arrays first;
encoding (F1) and the reliability weight are computed on the 256x256 crop afterwards.
"""
from __future__ import annotations

from pathlib import Path
from typing import Iterator

import numpy as np
import torch
from torch.utils.data import Dataset, Sampler

from .transforms import aux_channels, augment_sample, build_channels, build_optical

TEACHER_KEYS = ("p_t", "c_t", "cloud", "s2_valid")


# --------------------------------------------------------------------------- teacher maps
def load_teacher_raw(teacher_dir: Path, cid: str) -> dict[str, np.ndarray] | None:
    """Teacher maps as stored: uint8 p_t, c_t, cloud (x255) and bool s2_valid; None if missing."""
    f = Path(teacher_dir) / f"{cid}.npz"
    if not f.exists():
        return None
    z = np.load(f)
    return {k: (z[k].astype(bool) if k == "s2_valid" else z[k].astype(np.uint8)) for k in TEACHER_KEYS}


def to_float(t: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    """uint8 x255 -> float32 [0, 1]; bool stays bool."""
    return {k: (v if v.dtype == bool else v.astype(np.float32) / 255.0) for k, v in t.items()}


def load_teacher(teacher_dir: Path, cid: str) -> dict[str, np.ndarray] | None:
    """Teacher maps as float32 in [0,1] (p_t, c_t, cloud) + bool s2_valid, or None."""
    t = load_teacher_raw(teacher_dir, cid)
    return None if t is None else to_float(t)


def reliability_weight(t: dict[str, np.ndarray], mode: str, gamma: float,
                       cloud_map: tuple[np.ndarray, np.ndarray] | None = None) -> np.ndarray:
    """Per-pixel reliability ``w`` (spec Section 7.5), ``t`` in float form.

    weighted : w = c_t**gamma * (1 - cloud) * s2_valid
    uniform  : w = s2_valid
    cloud_map: optional (x, y) monotone lookup that maps raw s2cloudless probability to a
               label-calibrated cloud probability (fitted on TRAIN chips by 08_cloud_mask.py).
    """
    valid = t["s2_valid"].astype(np.float32)
    if mode == "uniform":
        return valid
    if mode == "weighted":
        cloud = t["cloud"] if cloud_map is None else np.interp(t["cloud"], *cloud_map).astype(np.float32)
        return ((t["c_t"] ** gamma) * (1.0 - cloud) * valid).astype(np.float32)
    raise ValueError(f"unknown kd weighting mode {mode}")


def load_cloud_map(cfg: dict) -> tuple[np.ndarray, np.ndarray] | None:
    """Return the label-calibrated cloud lookup if ``kd.cloud_calibration == 'label'``."""
    if cfg["kd"].get("cloud_calibration", "none") != "label":
        return None
    from .utils import data_path, load_json

    js = load_json(data_path(cfg, "teacher").parent / "cloud_calibration.json")
    return np.asarray(js["x"], np.float32), np.asarray(js["y"], np.float32)


def _load_npz(path: Path, speckle: bool, aux: list[str] | None = None) -> dict[str, np.ndarray]:
    z = np.load(path)
    s1 = z["s1_lee"] if speckle and "s1_lee" in z.files else z["s1"]
    out = {"s1": s1.astype(np.float16)}
    if "label" in z.files:
        out["label"] = z["label"].astype(np.int8)
    if aux:  # data/processed/<split>/<id>.npz -> data/aux_static/<split>/<id>.npz (scripts/26_fetch_aux.py)
        a = np.load(path.parents[2] / "aux_static" / path.parent.name / path.name)
        out["aux"] = aux_channels(a["dem"], a["occ"], aux)
    return out


class _BaseDataset(Dataset):
    def __init__(self, cfg: dict, stats: dict, train: bool) -> None:
        self.cfg = cfg
        self.stats = stats
        self.train = train
        self.f1 = bool(cfg["features"]["f1"])
        self.speckle = bool(cfg["features"].get("f1_speckle", False)) and self.f1
        self.kd_mode = cfg["features"]["f3"]
        self.gamma = float(cfg["kd"]["gamma"])
        self.crop = int(cfg["train"]["crop"]) if train else None
        self.jitter = float(cfg["train"].get("jitter_db", 1.0)) if (train and self.f1) else 0.0
        self.rng = np.random.default_rng(int(cfg.get("seed", 0)))
        self.cloud_map = load_cloud_map(cfg) if self.kd_mode == "weighted" else None
        self.optical = cfg["features"].get("sensor", "s1") == "s2"  # the caches then hold 6 optical bands under "s1"
        self.aux = list(cfg["features"].get("aux", []) or [])

    def reseed(self, seed: int) -> None:
        self.rng = np.random.default_rng(seed)

    def _encode(self, s1: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        if self.optical:
            g, o = (float(self.rng.uniform(0.85, 1.15)), float(self.rng.uniform(-0.03, 0.03))) if self.train else (1.0, 0.0)
            return build_optical(s1, self.stats, g, o)
        j = float(self.rng.uniform(-self.jitter, self.jitter)) if self.jitter else 0.0
        return build_channels(s1.astype(np.float32), self.stats, self.f1, j)

    def _prepare(self, arrs: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
        """Augment compact arrays (train only), then encode S1 and build teacher target / weight."""
        if self.train:
            arrs = augment_sample(arrs, self.rng, self.crop)
        x, finite = self._encode(arrs.pop("s1"))
        if "aux" in arrs:
            x = np.concatenate([x, arrs.pop("aux").astype(np.float32)])
        arrs["x"], arrs["finite"] = x, finite
        if "p_t" in arrs:
            t = to_float({k: arrs.pop(k) for k in TEACHER_KEYS})
            arrs["p_t"] = t["p_t"]
            arrs["w"] = reliability_weight(t, self.kd_mode, self.gamma, self.cloud_map)
        return arrs


class HandDataset(_BaseDataset):
    """Hand-labelled chips. Item: x (3,H,W), y (H,W) int64 with -1 kept, valid (H,W) bool,
    and when teacher maps exist (train ids only): p_t, w (float)."""

    def __init__(self, split: str, cfg: dict, stats: dict, ids: list[str], processed_dir: Path,
                 teacher_dir: Path | None = None, train: bool = False) -> None:
        super().__init__(cfg, stats, train)
        self.split = split
        self.ids = list(ids)
        folder = {"NEG_": "neg", "JRC_": "neg", "FLD_": "flood"}  # extra chips of scripts 28 and 34
        self.items = [_load_npz(Path(processed_dir) / folder.get(c[:4], split) / f"{c}.npz", self.speckle, self.aux)
                      for c in self.ids]
        self.teacher = [load_teacher_raw(teacher_dir, c) if teacher_dir else None for c in self.ids]
        self.use_kd = train and self.kd_mode != "off" and all(t is not None for t in self.teacher)

    def __len__(self) -> int:
        return len(self.ids)

    def __getitem__(self, i: int) -> dict[str, torch.Tensor]:
        it = self.items[i]
        arrs: dict[str, np.ndarray] = {"s1": it["s1"], "y": it["label"]}
        if "aux" in it:
            arrs["aux"] = it["aux"]
        if self.use_kd:
            arrs.update(self.teacher[i])  # type: ignore[arg-type]
        arrs = self._prepare(arrs)
        y = arrs["y"].astype(np.int64)
        out = {
            "x": torch.from_numpy(arrs["x"]),
            "y": torch.from_numpy(y),
            "valid": torch.from_numpy((y != -1) & arrs["finite"]),
            "finite": torch.from_numpy(arrs["finite"]),
            "is_hand": torch.tensor(True),
        }
        if self.use_kd:
            out["p_t"] = torch.from_numpy(arrs["p_t"])
            out["w"] = torch.from_numpy(arrs["w"])
        else:
            out["p_t"] = torch.zeros_like(out["x"][0])
            out["w"] = torch.zeros_like(out["x"][0])
        return out


class WeakDataset(_BaseDataset):
    """Weak (unlabelled) chips with teacher soft labels. Item: x, p_t, w, finite (valid S1)."""

    def __init__(self, cfg: dict, stats: dict, ids: list[str], processed_dir: Path, teacher_dir: Path) -> None:
        super().__init__(cfg, stats, train=True)
        keep, items, teach = [], [], []
        for c in ids:
            t = load_teacher_raw(teacher_dir, c)
            f = Path(processed_dir) / "weak" / f"{c}.npz"
            if t is None or not f.exists():
                continue
            keep.append(c)
            items.append(_load_npz(f, self.speckle, self.aux))
            teach.append(t)
        self.ids, self.items, self.teacher = keep, items, teach

    def __len__(self) -> int:
        return len(self.ids)

    def __getitem__(self, i: int) -> dict[str, torch.Tensor]:
        it = self.items[i]
        arrs = self._prepare({"s1": it["s1"], **({"aux": it["aux"]} if "aux" in it else {}), **self.teacher[i]})
        fin = torch.from_numpy(arrs["finite"])
        return {
            "x": torch.from_numpy(arrs["x"]),
            "y": torch.full(fin.shape, -1, dtype=torch.int64),
            "valid": torch.zeros_like(fin),
            "finite": fin,
            "is_hand": torch.tensor(False),
            "p_t": torch.from_numpy(arrs["p_t"]),
            "w": torch.from_numpy(arrs["w"]),
        }


class ConcatHandWeak(Dataset):
    """Index space: [0, n_hand) -> hand, [n_hand, n_hand + n_weak) -> weak."""

    def __init__(self, hand: HandDataset, weak: WeakDataset | None) -> None:
        self.hand, self.weak = hand, weak
        self.n_hand = len(hand)
        self.n_weak = len(weak) if weak is not None else 0

    def __len__(self) -> int:
        return self.n_hand + self.n_weak

    def __getitem__(self, i: int) -> dict[str, torch.Tensor]:
        return self.hand[i] if i < self.n_hand else self.weak[i - self.n_hand]  # type: ignore[index]


class MixedBatchSampler(Sampler[list[int]]):
    """Yields ``steps`` batches. With weak data: half hand, half weak; otherwise hand only.

    Steps per epoch are fixed to ``steps_mult * ceil(n_hand / (batch_size/2))`` for *all* runs so that
    KD and non-KD runs receive the same number of optimiser updates (see docs/DEVIATIONS.md D7).
    ``steps_mult`` > 1 lengthens every epoch (training-budget study, D36); the default 1 is the original schedule.
    """

    def __init__(self, n_hand: int, n_weak: int, batch_size: int, seed: int, steps_mult: int = 1) -> None:
        self.n_hand, self.n_weak, self.bs = n_hand, n_weak, batch_size
        self.half = batch_size // 2
        self.steps = int(np.ceil(n_hand / self.half)) * max(1, int(steps_mult))
        self.rng = np.random.default_rng(seed)

    def __len__(self) -> int:
        return self.steps

    def _stream(self, n: int, offset: int) -> Iterator[int]:
        while True:
            for j in self.rng.permutation(n):
                yield int(j) + offset

    def __iter__(self) -> Iterator[list[int]]:
        hand = self._stream(self.n_hand, 0)
        weak = self._stream(self.n_weak, self.n_hand) if self.n_weak else None
        for _ in range(self.steps):
            if weak is not None:
                yield [next(hand) for _ in range(self.half)] + [next(weak) for _ in range(self.bs - self.half)]
            else:
                yield [next(hand) for _ in range(self.bs)]
