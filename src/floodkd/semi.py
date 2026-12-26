"""Mean-teacher consistency (Tarvainen & Valpola, 2017) for the SAR student (follow-up Tier 2).

An exponential-moving-average (EMA) copy of the student labels every chip (hand and weak); the student, which sees a
noise-perturbed input and active dropout, is trained to agree with it. Optionally the teacher-KD weight is scaled by
the agreement between the optical teacher and the EMA student ("agree" weighting)."""
from __future__ import annotations

import copy
import math

import torch

EPS = 1e-6


def make_ema(model: torch.nn.Module) -> torch.nn.Module:
    """Frozen copy of ``model`` in eval mode (no dropout)."""
    ema = copy.deepcopy(model).eval()
    for p in ema.parameters():
        p.requires_grad_(False)
    return ema


@torch.no_grad()
def ema_update(ema: torch.nn.Module, model: torch.nn.Module, decay: float) -> None:
    """ema <- decay * ema + (1 - decay) * model for parameters; buffers (BN statistics) are copied."""
    for pe, p in zip(ema.parameters(), model.parameters()):
        pe.mul_(decay).add_(p.detach(), alpha=1.0 - decay)
    for be, b in zip(ema.buffers(), model.buffers()):
        be.copy_(b)


def sigmoid_rampup(t: float, length: float) -> float:
    """exp(-5 (1 - t/length)^2), rising from ~0.007 to 1 over ``length`` epochs (Laine & Aila, 2017)."""
    if length <= 0:
        return 1.0
    r = min(max(t / length, 0.0), 1.0)
    return float(math.exp(-5.0 * (1.0 - r) ** 2))


def consistency_loss(z_s: torch.Tensor, z_e: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """Masked mean squared difference of water probabilities. z_s, z_e (B, 1, H, W) logits; mask (B, H, W)."""
    d = (torch.sigmoid(z_s[:, 0].float()) - torch.sigmoid(z_e[:, 0].float())) ** 2
    m = mask.float()
    return (d * m).sum() / (m.sum() + EPS)


def agreement_weight(w: torch.Tensor, p_t: torch.Tensor, z_e: torch.Tensor) -> torch.Tensor:
    """Scale KD weights by teacher / EMA-student agreement: w * (1 - |p_t - sigmoid(z_e)|)."""
    return w * (1.0 - (p_t.float() - torch.sigmoid(z_e[:, 0].float())).abs())
