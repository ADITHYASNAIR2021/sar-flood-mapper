"""Teacher (Prithvi-EO-2.0-300M-TL-Sen1Floods11) loading and inference helpers. **Env B only** (TerraTorch).

Verified against the HF repo (revision 91ce9d38) config.yaml / inference.py and TerraTorch 1.1.1:
  * bands BLUE, GREEN, RED, NIR_NARROW, SWIR_1, SWIR_2 = S2Hand indices [1, 2, 3, 8, 11, 12]
  * reflectance = DN * 1e-4 (constant_scale), then per-band (x - mean) / std with TerraTorch's
    Sen1Floods11NonGeoDataModule MEANS / STDS
  * 2 classes, water = index 1; use_metadata = false (no time/location inputs)
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
import yaml

ROOT = Path(__file__).resolve().parents[1]
MODEL_DIR = ROOT / "models" / "prithvi_sen1floods11"
CKPT = MODEL_DIR / "Prithvi-EO-V2-300M-TL-Sen1Floods11.pt"
CONFIG = MODEL_DIR / "config.yaml"
BAND_IDX = [1, 2, 3, 8, 11, 12]
WATER = 1


def load_teacher(device: torch.device) -> tuple[torch.nn.Module, np.ndarray, np.ndarray, list[str]]:
    """Build the TerraTorch encoder-decoder from the repo config and load the fine-tuned weights."""
    from terratorch.datamodules.sen1floods11 import MEANS, STDS
    from terratorch.tasks import SemanticSegmentationTask

    cfg = yaml.safe_load(CONFIG.read_text())
    init = cfg["model"]["init_args"]
    margs = dict(init["model_args"])
    margs["backbone_pretrained"] = False  # weights come from the fine-tuned checkpoint
    task = SemanticSegmentationTask(model_args=margs, model_factory=init["model_factory"], loss=init["loss"],
                                    ignore_index=init["ignore_index"])
    ck = torch.load(CKPT, map_location="cpu", weights_only=True)
    missing, unexpected = task.load_state_dict(ck["state_dict"], strict=False)
    missing = [k for k in missing if "criterion" not in k]
    if missing or unexpected:
        raise RuntimeError(f"teacher weight mismatch: missing {missing[:5]} unexpected {unexpected[:5]}")
    model = task.model.to(device).eval()
    bands = cfg["data"]["init_args"]["bands"]
    mean = np.array([MEANS[b] for b in bands], np.float32)
    std = np.array([STDS[b] for b in bands], np.float32)
    return model, mean, std, bands


def preprocess(s2_dn: np.ndarray, mean: np.ndarray, std: np.ndarray) -> np.ndarray:
    """(13, H, W) DN -> normalised (6, H, W) float32 for the teacher."""
    x = s2_dn[BAND_IDX].astype(np.float32) * 1e-4
    x = np.nan_to_num(x, nan=0.0)
    return (x - mean[:, None, None]) / std[:, None, None]


@torch.no_grad()
def teacher_prob(model: torch.nn.Module, xs: np.ndarray, device: torch.device) -> np.ndarray:
    """Batch (B, 6, H, W) normalised -> water probability (B, H, W) via softmax over the 2 logits."""
    x = torch.from_numpy(xs).to(device)
    with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=device.type == "cuda"):
        out = model(x)
    logits = (out.output if hasattr(out, "output") else out).float()
    return torch.softmax(logits, 1)[:, WATER].cpu().numpy()


def teacher_prob_tta(model: torch.nn.Module, xs: np.ndarray, device: torch.device) -> np.ndarray:
    """Water probability averaged over the 4 flips {id, horizontal, vertical, both} (follow-up Tier 2)."""
    acc = np.zeros((xs.shape[0], *xs.shape[-2:]), np.float32)
    for axes in ((), (-1,), (-2,), (-2, -1)):
        v = np.ascontiguousarray(np.flip(xs, axes)) if axes else xs
        p = teacher_prob(model, v, device)
        acc += np.flip(p, axes) if axes else p
    return acc / 4.0
