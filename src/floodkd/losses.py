"""Loss functions (spec Section 10). All reductions are over masked pixels only."""
from __future__ import annotations

import torch
import torch.nn.functional as F

EPS = 1e-6


def _flat(z: torch.Tensor) -> torch.Tensor:
    """(B,1,H,W) or (B,H,W) -> (B,H,W) float32."""
    return (z[:, 0] if z.dim() == 4 else z).float()


def masked_bce(z: torch.Tensor, y: torch.Tensor, m: torch.Tensor) -> torch.Tensor:
    """BCE-with-logits averaged over pixels where ``m`` is True."""
    z, y, m = _flat(z), y.float().clamp(0, 1), m.float()
    l = F.binary_cross_entropy_with_logits(z, y, reduction="none")
    return (l * m).sum() / (m.sum() + EPS)


def soft_dice(z: torch.Tensor, y: torch.Tensor, m: torch.Tensor) -> torch.Tensor:
    """1 - Dice on the water class, computed over the whole batch."""
    p = torch.sigmoid(_flat(z))
    y, m = y.float().clamp(0, 1), m.float()
    inter = (m * p * y).sum()
    return 1.0 - (2.0 * inter + EPS) / ((m * p).sum() + (m * y).sum() + EPS)


def focal(z: torch.Tensor, y: torch.Tensor, m: torch.Tensor, alpha: float = 0.75, gamma: float = 2.0) -> torch.Tensor:
    """Binary focal loss (Lin et al. 2017), numerically stable via BCE-with-logits."""
    z = _flat(z)
    y, m = y.float().clamp(0, 1), m.float()
    bce = F.binary_cross_entropy_with_logits(z, y, reduction="none")
    p = torch.sigmoid(z)
    p_t = p * y + (1 - p) * (1 - y)
    a_t = alpha * y + (1 - alpha) * (1 - y)
    l = a_t * (1 - p_t) ** gamma * bce
    return (l * m).sum() / (m.sum() + EPS)


def supervised_loss(z: torch.Tensor, y: torch.Tensor, m: torch.Tensor, f4: bool,
                    alpha: float = 0.75, gamma: float = 2.0) -> torch.Tensor:
    """F4 on: Dice + Focal; off: BCE."""
    if f4:
        return soft_dice(z, y, m) + focal(z, y, m, alpha, gamma)
    return masked_bce(z, y, m)


def kd_loss(z_s: torch.Tensor, p_t: torch.Tensor, w: torch.Tensor, m_t: torch.Tensor, tau: float = 2.0) -> torch.Tensor:
    """Reliability-weighted soft-target distillation (spec Section 10.2).

    z_t = logit(clamp(p_t)), q_t = sigmoid(z_t / tau), loss = tau^2 * sum(w m BCE(z_s/tau, q_t)) / sum(w m).
    The BCE has its minimum at q_s = q_t, so we subtract the target entropy to make the loss
    exactly zero when the student matches the teacher (a constant; gradients are unchanged).
    """
    z_s = _flat(z_s)
    p_t = p_t.float().clamp(1 / 255, 254 / 255)
    z_t = torch.log(p_t) - torch.log1p(-p_t)
    q_t = torch.sigmoid(z_t / tau)
    bce = F.binary_cross_entropy_with_logits(z_s / tau, q_t, reduction="none")
    ent = F.binary_cross_entropy(q_t, q_t, reduction="none")
    wm = w.float() * m_t.float()
    return tau ** 2 * ((bce - ent) * wm).sum() / (wm.sum() + EPS)
