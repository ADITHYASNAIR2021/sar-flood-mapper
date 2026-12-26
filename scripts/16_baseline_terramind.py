"""TerraMind-1.0-tiny, SAR-only (S1GRD) foundation-model baseline (spec Section 13). **Env B.**

Model (as in IBM's TerraMind Sen1Floods11 example): TerraTorch EncoderDecoderFactory with backbone
terramind_v1_tiny (pretrained, modality S1GRD), necks SelectIndices[2,5,8,11] -> ReshapeTokensToImage ->
LearnedInterpolateToPyramidal, UNetDecoder [512,256,128,64], 2 classes, CE loss ignoring -1.
Normalisation: TerraMind's own S1GRD stats (VV, VH dB; mean [-12.599, -20.293], std [5.195, 5.890]).
Training uses the same splits and cached S1 chips as the student (random 224 crops + flips/rot90);
model selection on validation water IoU. Inference: 3x3 overlapping 224 tiles over each 512 chip,
logits averaged. Predictions for valid / test / Bolivia are written as uint8 probabilities and scored
in Env A by scripts/score_external.py with the shared evaluator.

    .venv-teacher/Scripts/python scripts/16_baseline_terramind.py --seed 0
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from floodkd.io import load_splits  # noqa: E402
from floodkd.transforms import augment_sample  # noqa: E402

MEAN = np.array([-12.599, -20.293], np.float32)
STD = np.array([5.195, 5.890], np.float32)
TILE = 224
STARTS = [0, 144, 288]


def build_model() -> torch.nn.Module:
    from terratorch.models import EncoderDecoderFactory

    return EncoderDecoderFactory().build_model(
        task="segmentation", backbone="terramind_v1_tiny", backbone_pretrained=True,
        backbone_modalities=["S1GRD"],
        necks=[{"name": "SelectIndices", "indices": [2, 5, 8, 11]},
               {"name": "ReshapeTokensToImage", "remove_cls_token": False},
               {"name": "LearnedInterpolateToPyramidal"}],
        decoder="UNetDecoder", decoder_channels=[512, 256, 128, 64], num_classes=2, head_dropout=0.1)


def load(split: str) -> tuple[list[str], np.ndarray, np.ndarray]:
    ids = load_splits(ROOT / "data" / "splits")[split]
    xs, ys = [], []
    for c in ids:
        z = np.load(ROOT / "data" / "processed" / split / f"{c}.npz")
        s1 = z["s1"].astype(np.float32)
        x = (s1 - MEAN[:, None, None]) / STD[:, None, None]
        x[:, ~np.isfinite(s1).all(0)] = 0.0
        xs.append(np.nan_to_num(x, nan=0.0).astype(np.float16))
        y = z["label"].astype(np.int64)
        y[~np.isfinite(s1).all(0)] = -1
        ys.append(y)
    return ids, np.stack(xs), np.stack(ys)


def forward(model, x):
    out = model(x)
    return (out.output if hasattr(out, "output") else out).float()


@torch.no_grad()
def predict(model, X: np.ndarray, dev, bs: int = 9) -> np.ndarray:
    """Water probability (N, 512, 512) by averaging logits over 3x3 overlapping 224 tiles."""
    model.eval()
    out = np.zeros((len(X), 512, 512), np.float32)
    for n in range(len(X)):
        x = torch.from_numpy(X[n].astype(np.float32)).to(dev)
        tiles = torch.stack([x[:, r:r + TILE, c:c + TILE] for r in STARTS for c in STARTS])
        with torch.autocast(dev.type, dtype=torch.float16, enabled=dev.type == "cuda"):
            lg = forward(model, tiles)
        acc = torch.zeros(2, 512, 512, device=dev)
        cnt = torch.zeros(1, 512, 512, device=dev)
        for k, (r, c) in enumerate([(r, c) for r in STARTS for c in STARTS]):
            acc[:, r:r + TILE, c:c + TILE] += lg[k]
            cnt[:, r:r + TILE, c:c + TILE] += 1
        out[n] = torch.softmax(acc / cnt, 0)[1].cpu().numpy()
    return out


def water_iou(P: np.ndarray, Y: np.ndarray) -> float:
    v = Y != -1
    p, t = (P >= 0.5) & v, (Y == 1) & v
    return float((p & t).sum() / max((p | t).sum(), 1))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--epochs", type=int, default=60)
    ap.add_argument("--bs", type=int, default=8)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--patience", type=int, default=15)
    args = ap.parse_args()
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    run = ROOT / "runs" / f"TERRAMIND_TINY_S1_seed{args.seed}"
    run.mkdir(parents=True, exist_ok=True)
    data = {s: load(s) for s in ("train", "valid", "test", "bolivia")}
    _, Xtr, Ytr = data["train"]
    model = build_model().to(dev)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"TerraMind-tiny S1 params {n_params / 1e6:.2f}M | train {len(Xtr)}", flush=True)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.05)
    steps = math.ceil(len(Xtr) / args.bs) * 2  # same update budget logic as the students (D7)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, args.lr, total_steps=args.epochs * steps, pct_start=0.05)
    scaler = torch.amp.GradScaler("cuda", enabled=dev.type == "cuda")
    rng = np.random.default_rng(args.seed)
    best, best_ep, bad = -1.0, -1, 0
    with open(run / "metrics.csv", "w", newline="") as f:
        csv.writer(f).writerow(["epoch", "loss", "val_water_iou", "time_s"])
    for ep in range(args.epochs):
        model.train()
        t0, tot = time.time(), 0.0
        for _ in range(steps):
            idx = rng.integers(0, len(Xtr), args.bs)
            b = [augment_sample({"x": Xtr[i], "y": Ytr[i]}, rng, TILE) for i in idx]
            x = torch.from_numpy(np.stack([s["x"] for s in b]).astype(np.float32)).to(dev)
            y = torch.from_numpy(np.stack([s["y"] for s in b])).to(dev)
            with torch.autocast(dev.type, dtype=torch.float16, enabled=dev.type == "cuda"):
                lg = forward(model, x)
            loss = F.cross_entropy(lg.float(), y, ignore_index=-1)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(opt)
            scaler.update()
            sched.step()
            tot += loss.item()
        iou = water_iou(predict(model, data["valid"][1], dev), data["valid"][2])
        with open(run / "metrics.csv", "a", newline="") as f:
            csv.writer(f).writerow([ep, tot / steps, iou, time.time() - t0])
        star = iou > best
        if star:
            best, best_ep, bad = iou, ep, 0
            torch.save(model.state_dict(), run / "best.pt")
        else:
            bad += 1
        print(f"ep {ep:3d} loss {tot / steps:.4f} val IoU {iou:.4f} {time.time() - t0:.0f}s{' *' if star else ''}",
              flush=True)
        if bad >= args.patience:
            break
    model.load_state_dict(torch.load(run / "best.pt", map_location=dev, weights_only=True))
    for split in ("valid", "test", "bolivia"):
        ids, X, _ = data[split]
        P = predict(model, X, dev)
        d = run / "preds_all" / split
        d.mkdir(parents=True, exist_ok=True)
        for c, p in zip(ids, P):
            np.savez_compressed(d / f"{c}.npz", prob=np.round(p * 255).astype(np.uint8))
    (run / "train_summary.json").write_text(json.dumps(
        {"run_id": "TERRAMIND_TINY_S1", "seed": args.seed, "best_val_water_iou": best, "best_epoch": best_ep,
         "params": n_params}, indent=2))
    print(f"done; best val IoU {best:.4f} @ {best_ep}")


if __name__ == "__main__":
    main()
