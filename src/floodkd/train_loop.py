"""Training / validation loop for the SAR student (spec Section 11)."""
from __future__ import annotations

import csv
import math
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

from .dataset import ConcatHandWeak, HandDataset, MixedBatchSampler, WeakDataset
from .io import load_splits
from .losses import kd_loss, supervised_loss
from .metrics import CalibrationAccumulator, Confusion, summary
from .models import build_student, count_params, model_size_mb, param_groups
from .semi import agreement_weight, consistency_loss, ema_update, make_ema, sigmoid_rampup
from .utils import (data_path, env_info, get_logger, load_checkpoint, load_json, save_checkpoint, save_json,
                    save_yaml, seed_everything)


# --------------------------------------------------------------------------- data
def load_weak_ids(cfg: dict) -> list[str]:
    f = data_path(cfg, "weak_selected")
    if not f.exists():
        return []
    return pd.read_csv(f)["chip_id"].astype(str).tolist()


def build_datasets(cfg: dict, splits: tuple[str, ...] = ("train", "valid")) -> dict[str, torch.utils.data.Dataset]:
    """Construct datasets. Train gets teacher maps (if F3 != off) and the weak set."""
    stats = load_json(data_path(cfg, "stats"))
    ids = load_splits(data_path(cfg, "splits"))
    proc = data_path(cfg, "processed")
    tdir = data_path(cfg, "teacher")
    if cfg["kd"].get("weak_source", "teacher") == "index":
        tdir = tdir.parent / "teacher_index"
    out: dict[str, torch.utils.data.Dataset] = {}
    for s in splits:
        if s == "train":
            tr_ids = ids["train"]
            frac = float(cfg["train"].get("hand_fraction", 1.0))
            if frac < 1.0:
                rng = np.random.default_rng(1234)
                tr_ids = sorted(rng.choice(tr_ids, int(round(frac * len(tr_ids))), replace=False).tolist())
            if cfg["train"].get("negatives"):  # hard negatives, label 0 (scripts/28_fetch_negatives.py)
                tr_ids = list(tr_ids) + pd.read_csv(data_path(cfg, "splits") / "negatives.csv").chip_id.tolist()
            if cfg["train"].get("jrc_water"):  # same web radar source, JRC-labelled water + land (script 28)
                tr_ids = list(tr_ids) + pd.read_csv(data_path(cfg, "splits") / "jrc_water.csv").chip_id.tolist()
            if cfg["train"].get("flood_chips"):  # floods of 2021-2026 (script 34); one fold can be left out for selection
                fl = pd.read_csv(data_path(cfg, "splits") / "flood_chips.csv")
                tr_ids = list(tr_ids) + fl[fl.fold != int(cfg["train"].get("flood_holdout_fold", -1))].chip_id.tolist()
            hand = HandDataset("train", cfg, stats, tr_ids, proc,
                               tdir if cfg["features"]["f3"] != "off" else None, train=True)
            weak = None
            if cfg["features"]["f3"] != "off":
                if not hand.use_kd:
                    raise RuntimeError("F3 on but teacher maps missing for some train chips; run 07_teacher_infer.py")
                weak = WeakDataset(cfg, stats, load_weak_ids(cfg), proc, tdir)
                if len(weak) == 0:
                    raise RuntimeError("F3 on but no weak chips with teacher maps found")
            out["train"] = ConcatHandWeak(hand, weak)
        else:
            out[s] = HandDataset(s, cfg, stats, ids[s], proc, None, train=False)
    return out


# --------------------------------------------------------------------------- schedule
def lr_lambda(epoch_float: float, warmup: int, total: int, base: float, min_lr: float) -> float:
    """Linear warm-up then cosine to ``min_lr`` (returns a multiplier of ``base``)."""
    if epoch_float < warmup:
        return max(epoch_float / max(warmup, 1), 1e-3)
    prog = min((epoch_float - warmup) / max(total - warmup, 1), 1.0)
    return (min_lr + (base - min_lr) * 0.5 * (1 + math.cos(math.pi * prog))) / base


# --------------------------------------------------------------------------- inference
@torch.no_grad()
def predict_logits(model: torch.nn.Module, ds: HandDataset, device: torch.device, amp: bool = True,
                   batch_size: int = 8) -> list[np.ndarray]:
    """Full-chip logits (H, W) float32 for every chip of a non-train dataset."""
    model.eval()
    outs: list[np.ndarray] = []
    loader = DataLoader(ds, batch_size=batch_size, shuffle=False, num_workers=0)
    for b in loader:
        x = b["x"].to(device, non_blocking=True)
        with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=amp and device.type == "cuda"):
            z = model(x)
        outs.extend(z[:, 0].float().cpu().numpy())
    return outs


def score(logits: list[np.ndarray], ds: HandDataset, temperature: float = 1.0, threshold: float = 0.5,
          bins: int = 15) -> tuple[dict, Confusion, CalibrationAccumulator]:
    """Pooled water-IoU etc. + ECE for a list of logits aligned with ``ds``."""
    conf = Confusion()
    cal = CalibrationAccumulator(bins)
    for z, it in zip(logits, ds.items):
        y = it["label"]
        valid = (y != -1) & np.isfinite(it["s1"]).all(0)
        p = 1.0 / (1.0 + np.exp(-z / temperature))
        conf.update(p >= threshold, y == 1, valid)
        cal.update(p, (y == 1), valid)
    res = summary(conf)
    res.update(cal.summary())
    return res, conf, cal


# --------------------------------------------------------------------------- training
def train(cfg: dict, run_dir: Path, resume: bool = False) -> dict:
    """Train one student run; writes metrics.csv, best.pt, last.pt, config.yaml, env.json."""
    run_dir.mkdir(parents=True, exist_ok=True)
    log = get_logger("floodkd.train", run_dir / "stdout.log")
    seed = int(cfg["seed"])
    tc = cfg["train"]
    seed_everything(seed, deterministic=bool(tc.get("deterministic", True)))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    save_yaml(cfg, run_dir / "config.yaml")
    save_json(env_info(), run_dir / "env.json")

    ds = build_datasets(cfg)
    train_ds: ConcatHandWeak = ds["train"]  # type: ignore[assignment]
    val_ds: HandDataset = ds["valid"]  # type: ignore[assignment]
    train_ds.hand.reseed(seed)
    if train_ds.weak is not None:
        train_ds.weak.reseed(seed + 10_000)
    sampler = MixedBatchSampler(train_ds.n_hand, train_ds.n_weak, int(tc["batch_size"]), seed,
                                int(tc.get("steps_mult", 1)))
    loader = DataLoader(train_ds, batch_sampler=sampler, num_workers=0, pin_memory=True)
    log.info(f"run {cfg['run_id']} seed {seed} | hand {train_ds.n_hand} weak {train_ds.n_weak} | "
             f"steps/epoch {len(sampler)} | device {device}")

    model = build_student(cfg).to(device)
    n_params = count_params(model)
    log.info(f"student {cfg['model']['arch']}/{cfg['model'].get('encoder')} params {n_params/1e6:.2f}M "
             f"size {model_size_mb(model):.1f}MB")
    groups = param_groups(model, float(tc["lr_encoder"]), float(tc["lr_decoder"]), float(tc["weight_decay"]))
    base_lrs = [g["lr"] for g in groups]
    opt = torch.optim.AdamW(groups)
    scaler = torch.amp.GradScaler("cuda", enabled=bool(tc["amp"]) and device.type == "cuda")

    epochs = int(tc["epochs"])
    sc = cfg.get("semi", {}) or {}
    mt = sc.get("mode", "none") == "mean_teacher"  # follow-up Tier 2 (src/floodkd/semi.py)
    agree = bool(cfg["kd"].get("agree", False))
    if agree and not mt:
        raise ValueError("kd.agree needs semi.mode: mean_teacher (agreement is measured against the EMA student)")
    ema = make_ema(model) if mt else None
    mu, decay = float(sc.get("weight", 3.0)), float(sc.get("ema_decay", 0.99))
    ramp, noise = float(sc.get("rampup_epochs", 10)), float(sc.get("input_noise", 0.1))
    start_epoch, best_iou, best_epoch, bad = 0, -1.0, -1, 0
    if resume and (run_dir / "last_state.pt").exists():
        st = torch.load(run_dir / "last_state.pt", map_location=device, weights_only=True)
        model.load_state_dict(st["model"])
        if ema is not None and "ema" in st:
            ema.load_state_dict(st["ema"])
        opt.load_state_dict(st["opt"])
        scaler.load_state_dict(st["scaler"])
        start_epoch, best_iou, best_epoch, bad = st["epoch"] + 1, st["best_iou"], st["best_epoch"], st["bad"]
        log.info(f"resumed from epoch {start_epoch}")

    f3 = cfg["features"]["f3"]
    f4 = bool(cfg["features"]["f4"])
    lam, tau = float(cfg["kd"]["lambda"]), float(cfg["kd"]["tau"])
    alpha, gam = float(cfg["loss"]["focal_alpha"]), float(cfg["loss"]["focal_gamma"])
    metrics_path = run_dir / "metrics.csv"
    fields = ["epoch", "lr_enc", "lr_dec", "loss", "loss_sup", "loss_kd", "val_water_iou", "val_f1", "val_ece",
              "val_chip_iou", "time_s", "loss_cons"]
    if start_epoch == 0:
        with open(metrics_path, "w", newline="") as f:
            csv.writer(f).writerow(fields)

    steps = len(sampler)
    for epoch in range(start_epoch, epochs):
        model.train()
        t0 = time.time()
        sums = np.zeros(4)
        for i, b in enumerate(loader):
            ef = epoch + i / steps
            for g, base in zip(opt.param_groups, base_lrs):
                g["lr"] = base * lr_lambda(ef, int(tc["warmup_epochs"]), epochs, base, float(tc["min_lr"]))
            x = b["x"].to(device, non_blocking=True)
            y = b["y"].to(device, non_blocking=True)
            valid = b["valid"].to(device, non_blocking=True)
            is_hand = b["is_hand"].to(device)
            m_t = b["finite"].to(device)
            x_s = x + noise * torch.randn_like(x) * m_t[:, None] if mt else x
            with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=scaler.is_enabled()):
                z = model(x_s)
                z_e = ema(x) if mt else None
            z = z.float()
            hv = valid & is_hand[:, None, None]
            l_sup = supervised_loss(z, y, hv, f4, alpha, gam)
            if f3 != "off":
                p_t, w = b["p_t"].to(device), b["w"].to(device)
                if agree:
                    w = agreement_weight(w, p_t, z_e.detach())
                l_kd = kd_loss(z, p_t, w, m_t, tau)
            else:
                l_kd = torch.zeros((), device=device)
            l_cons = consistency_loss(z, z_e.detach(), m_t) if mt else torch.zeros((), device=device)
            loss = l_sup + lam * l_kd + (mu * sigmoid_rampup(ef, ramp) * l_cons if mt else 0.0)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), float(tc["grad_clip"]))
            scaler.step(opt)
            scaler.update()
            if mt:
                ema_update(ema, model, decay)
            sums += [loss.item(), l_sup.item(), l_kd.item(), l_cons.item()]
        sums /= steps

        eval_model = ema if (mt and sc.get("eval_ema", True)) else model  # the EMA student is the one kept
        logits = predict_logits(eval_model, val_ds, device, bool(tc["amp"]))
        res, _, _ = score(logits, val_ds)
        dt = time.time() - t0
        row = [epoch, opt.param_groups[0]["lr"], opt.param_groups[1]["lr"], *sums[:3].tolist(),
               res["water_iou"], res["f1"], res["ece"], res["chip_mean_iou"], dt, sums[3]]
        with open(metrics_path, "a", newline="") as f:
            csv.writer(f).writerow(row)
        improved = res["water_iou"] > best_iou
        if improved:
            best_iou, best_epoch, bad = res["water_iou"], epoch, 0
            save_checkpoint(eval_model.state_dict(), run_dir / "best.pt")
        else:
            bad += 1
        save_checkpoint(eval_model.state_dict(), run_dir / "last.pt")
        state = {"model": model.state_dict(), "opt": opt.state_dict(), "scaler": scaler.state_dict(),
                 "epoch": epoch, "best_iou": best_iou, "best_epoch": best_epoch, "bad": bad}
        if ema is not None:
            state["ema"] = ema.state_dict()
        torch.save(state, run_dir / "last_state.pt")
        log.info(f"ep {epoch:3d} loss {sums[0]:.4f} (sup {sums[1]:.4f} kd {sums[2]:.4f} cons {sums[3]:.4f}) | val IoU "
                 f"{res['water_iou']:.4f} F1 {res['f1']:.4f} ECE {res['ece']:.4f} | {dt:.1f}s"
                 f"{' *' if improved else ''}")
        if bad >= int(tc["patience"]):
            log.info(f"early stop at epoch {epoch} (best {best_iou:.4f} @ {best_epoch})")
            break

    (run_dir / "last_state.pt").unlink(missing_ok=True)
    final = {"run_id": cfg["run_id"], "seed": seed, "best_val_water_iou": best_iou, "best_epoch": best_epoch,
             "params": n_params, "size_mb": model_size_mb(model)}
    save_json(final, run_dir / "train_summary.json")
    log.info(f"done. best val water IoU {best_iou:.4f} @ epoch {best_epoch}")
    return final


def load_trained(run_dir: Path, device: torch.device | str = "cpu") -> tuple[torch.nn.Module, dict]:
    """Rebuild a student from ``run_dir/config.yaml`` and load ``best.pt``."""
    from .utils import load_config

    cfg = load_config(run_dir / "config.yaml")
    cfg["features"]["f2"] = False  # weights come from checkpoint; avoid re-downloading ImageNet weights
    model = build_student(cfg)
    model.load_state_dict(load_checkpoint(run_dir / "best.pt"))
    return model.to(device).eval(), load_config(run_dir / "config.yaml")
