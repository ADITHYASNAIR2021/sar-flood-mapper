"""Temperature scaling and MC-dropout uncertainty (feature F5, spec Sections 12.3-12.4)."""
from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F

from .models import set_mc_dropout


def fit_temperature(logits: torch.Tensor, labels: torch.Tensor, iters: int = 50) -> float:
    """Fit a single T > 0 minimising pixel NLL with LBFGS over log T.

    logits, labels : 1-D tensors of valid pixels (labels in {0,1}).
    """
    logits = logits.double()
    labels = labels.double()
    log_t = torch.zeros(1, dtype=torch.float64, requires_grad=True)
    opt = torch.optim.LBFGS([log_t], lr=0.1, max_iter=iters, line_search_fn="strong_wolfe")

    def closure() -> torch.Tensor:
        opt.zero_grad()
        loss = F.binary_cross_entropy_with_logits(logits / log_t.exp(), labels)
        loss.backward()
        return loss

    opt.step(closure)
    return float(log_t.exp().item())


def binary_entropy(p: np.ndarray | torch.Tensor):
    """Predictive entropy in nats, max ln 2."""
    if isinstance(p, torch.Tensor):
        p = p.clamp(1e-7, 1 - 1e-7)
        return -(p * p.log() + (1 - p) * (1 - p).log())
    p = np.clip(p, 1e-7, 1 - 1e-7)
    return -(p * np.log(p) + (1 - p) * np.log(1 - p))


def channel_contributions(feats: torch.Tensor, conv: torch.nn.Conv2d) -> tuple[torch.Tensor, torch.Tensor]:
    """Per-channel head contributions K_c = conv_c(f_c) (B, C, H, W) and the bias.

    Because the head is linear, head(f) = sum_c K_c + b, and with channel dropout (mask m_c, keep-scale
    1/(1-p)) head(drop(f)) = sum_c m_c K_c / (1-p) + b exactly.
    """
    w = conv.weight  # (1, C, k, k)
    c = w.shape[1]
    grouped = w.reshape(c, 1, *w.shape[2:])  # depthwise: one filter per input channel
    k = F.conv2d(feats, grouped, padding=conv.padding, groups=c)
    b = conv.bias if conv.bias is not None else torch.zeros(1, device=feats.device)
    return k, b


@torch.no_grad()
def mc_dropout_predict(model: torch.nn.Module, x: torch.Tensor, n: int = 20, temperature: float = 1.0,
                       amp: bool = True, seed: int | None = 0) -> tuple[torch.Tensor, torch.Tensor]:
    """MC-dropout (BatchNorm in eval). Returns mean prob and predictive entropy (nats).

    Fast exact path for ``DropoutSegModel``: dropout sits right before a linear head, so the encoder/decoder
    runs once and each of the ``n`` samples is a masked sum of per-channel head contributions. This gives
    the same distribution as ``n`` full stochastic forward passes at ~1/n of the cost.
    """
    from .models import DropoutSegModel

    model.eval()
    if isinstance(model, DropoutSegModel) and model.p > 0:
        with torch.autocast(device_type=x.device.type, dtype=torch.float16, enabled=amp and x.is_cuda):
            feats = model.features(x)
        k, b = channel_contributions(feats.float(), model.head_conv())
        g = torch.Generator(device=x.device)
        if seed is not None:
            g.manual_seed(seed)
        keep = (torch.rand((n, x.shape[0], k.shape[1]), generator=g, device=x.device) >= model.p).float()
        keep = keep / (1.0 - model.p)
        acc = torch.zeros((x.shape[0], 1, *x.shape[-2:]), device=x.device)
        for s in range(n):
            z = torch.einsum("bc,bchw->bhw", keep[s], k)[:, None] + b.view(1, -1, 1, 1)
            acc += torch.sigmoid(z / temperature)
        mean = acc / n
        return mean, binary_entropy(mean)
    model.eval()
    set_mc_dropout(model, True)
    acc = torch.zeros((x.shape[0], 1, *x.shape[-2:]), device=x.device)
    try:
        for _ in range(n):
            with torch.autocast(device_type=x.device.type, dtype=torch.float16, enabled=amp and x.is_cuda):
                z = model(x)
            acc += torch.sigmoid(z.float() / temperature)
    finally:
        set_mc_dropout(model, False)
    mean = acc / n
    return mean, binary_entropy(mean)
