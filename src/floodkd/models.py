"""Student models (spec Section 8): smp U-Net students with optional MC-dropout, and a SegFormer-B0 baseline."""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class DropoutSegModel(nn.Module):
    """Wraps an smp model: decoder -> Dropout2d -> segmentation head.

    Dropout is only active in train mode or when ``mc=True`` is set (MC-dropout inference).
    BatchNorm always follows the module's own train/eval mode.
    """

    def __init__(self, base: nn.Module, p: float) -> None:
        super().__init__()
        self.base = base
        self.p = p
        self.mc = False

    def features(self, x: torch.Tensor) -> torch.Tensor:
        """Decoder output (B, C, H, W), i.e. the tensor dropout is applied to."""
        return self.base.decoder(self.base.encoder(x))

    def head_conv(self) -> nn.Conv2d:
        """The linear segmentation-head convolution (smp head = Conv2d -> Identity -> Identity)."""
        convs = [m for m in self.base.segmentation_head.modules() if isinstance(m, nn.Conv2d)]
        assert len(convs) == 1, "expected a single conv in the segmentation head"
        return convs[0]

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        dec = self.features(x)
        if self.p > 0:
            dec = F.dropout2d(dec, self.p, training=self.training or self.mc)
        return self.base.segmentation_head(dec)


class SegFormerWrapper(nn.Module):
    """HuggingFace SegFormer with 3-channel input, 1 logit output upsampled to input size."""

    def __init__(self, pretrained: bool, dropout: float = 0.0) -> None:
        super().__init__()
        from transformers import SegformerConfig, SegformerForSemanticSegmentation

        name = "nvidia/mit-b0"
        if pretrained:
            self.net = SegformerForSemanticSegmentation.from_pretrained(name, num_labels=1, ignore_mismatched_sizes=True)
        else:
            self.net = SegformerForSemanticSegmentation(SegformerConfig.from_pretrained(name, num_labels=1))
        self.p = dropout
        self.mc = False

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        logits = self.net(pixel_values=x).logits
        return F.interpolate(logits, size=x.shape[-2:], mode="bilinear", align_corners=False)


def build_student(cfg: dict) -> nn.Module:
    """Build the student from ``cfg['model']`` and ``cfg['features']``."""
    import segmentation_models_pytorch as smp

    m = cfg["model"]
    f2 = bool(cfg["features"]["f2"])
    p = float(m.get("dropout", 0.1)) if cfg["features"]["f5"] else 0.0
    if m["arch"] == "segformer":
        return SegFormerWrapper(pretrained=f2, dropout=p)
    enc = m["encoder"]
    # smp>=0.5: timm-universal ("tu-") encoders take True/None, classic encoders take "imagenet"/None.
    weights = (True if enc.startswith("tu-") else "imagenet") if f2 else None
    n_in = 3 + len(cfg["features"].get("aux", []) or [])  # SAR channels + optional static aux inputs
    if cfg["features"].get("sensor", "s1") == "s2":
        n_in = 6  # optical student: B2, B3, B4, B8A, B11, B12
    base = smp.Unet(encoder_name=enc, encoder_weights=weights, in_channels=n_in, classes=1)
    return DropoutSegModel(base, p)


def set_mc_dropout(model: nn.Module, on: bool) -> None:
    """Enable/disable MC-dropout while keeping BatchNorm in eval mode."""
    for mod in model.modules():
        if hasattr(mod, "mc"):
            mod.mc = on


def count_params(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())


def model_size_mb(model: nn.Module) -> float:
    """FP32 parameter + buffer size in MB."""
    n = sum(p.numel() * p.element_size() for p in model.parameters())
    n += sum(b.numel() * b.element_size() for b in model.buffers())
    return n / 2**20


def param_groups(model: nn.Module, lr_enc: float, lr_dec: float, wd: float) -> list[dict]:
    """Encoder at ``lr_enc``; decoder/head (everything else) at ``lr_dec``."""
    enc, rest = [], []
    for n, p in model.named_parameters():
        if not p.requires_grad:
            continue
        is_enc = ".encoder." in f".{n}" or "segformer.encoder" in n
        (enc if is_enc else rest).append(p)
    return [
        {"params": enc, "lr": lr_enc, "weight_decay": wd, "name": "encoder"},
        {"params": rest, "lr": lr_dec, "weight_decay": wd, "name": "decoder"},
    ]
