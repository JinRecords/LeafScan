"""
engine.py — train/val loops with W&B logging and compute-unit (CU) tracking.

Usage:
    from src.engine import train, validate
    results = train(model, loaders, cfg, device)
"""

import time
import subprocess
from contextlib import nullcontext
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.cuda.amp import GradScaler, autocast

import wandb


# ── Helpers ───────────────────────────────────────────────────────────────

def set_seed(seed: int, deterministic: bool = True):
    import random, numpy as np
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    if deterministic:
        torch.use_deterministic_algorithms(True)
        torch.backends.cudnn.benchmark = False


def get_git_hash() -> str:
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"], stderr=subprocess.DEVNULL
        ).decode().strip()
    except Exception:
        return "unknown"


def _focal_loss(logits: torch.Tensor, targets: torch.Tensor, gamma: float, smoothing: float) -> torch.Tensor:
    ce = F.cross_entropy(logits, targets, label_smoothing=smoothing, reduction="none")
    pt = torch.exp(-ce)
    return ((1 - pt) ** gamma * ce).mean()


def _compute_loss(plant_logits, disease_logits, plant_targets, disease_targets, cfg_loss):
    gamma = cfg_loss.get("focal_gamma", 0.0)
    smoothing = cfg_loss.get("label_smoothing", 0.1)
    pw = cfg_loss.get("plant_weight", 1.0)
    dw = cfg_loss.get("disease_weight", 1.0)

    if gamma > 0:
        plant_loss = _focal_loss(plant_logits, plant_targets, gamma, smoothing)
        disease_loss = _focal_loss(disease_logits, disease_targets, gamma, smoothing)
    else:
        plant_loss = F.cross_entropy(plant_logits, plant_targets, label_smoothing=smoothing)
        disease_loss = F.cross_entropy(disease_logits, disease_targets, label_smoothing=smoothing)

    return pw * plant_loss + dw * disease_loss, plant_loss.item(), disease_loss.item()


# ── Mixup / CutMix ────────────────────────────────────────────────────────

def _mixup_batch(images, plant_labels, disease_labels, alpha):
    if alpha <= 0:
        return images, plant_labels, disease_labels, plant_labels, disease_labels, 1.0
    import numpy as np
    lam = np.random.beta(alpha, alpha)
    idx = torch.randperm(images.size(0), device=images.device)
    mixed = lam * images + (1 - lam) * images[idx]
    return mixed, plant_labels, disease_labels, plant_labels[idx], disease_labels[idx], lam


def _mixup_loss(logits_p, logits_d, y_p, y_d, y_p2, y_d2, lam, cfg_loss):
    loss1, pl1, dl1 = _compute_loss(logits_p, logits_d, y_p, y_d, cfg_loss)
    loss2, pl2, dl2 = _compute_loss(logits_p, logits_d, y_p2, y_d2, cfg_loss)
    loss = lam * loss1 + (1 - lam) * loss2
    return loss, lam * pl1 + (1 - lam) * pl2, lam * dl1 + (1 - lam) * dl2


# ── Core train/val loops ──────────────────────────────────────────────────

def train_one_epoch(model, loader, optimizer, scheduler, scaler, cfg, device, epoch):
    model.train()
    cfg_loss = cfg["training"]["loss"]
    mixup_alpha = cfg["augmentation"].get("mixup_alpha", 0.0)
    amp_enabled = cfg["training"].get("amp", True)

    total_loss = plant_loss_sum = disease_loss_sum = 0.0
    plant_correct = disease_correct = n = 0

    amp_ctx = autocast() if amp_enabled else nullcontext()

    for images, plant_labels, disease_labels in loader:
        images = images.to(device, non_blocking=True)
        plant_labels = plant_labels.to(device, non_blocking=True)
        disease_labels = disease_labels.to(device, non_blocking=True)

        images, yp, yd, yp2, yd2, lam = _mixup_batch(
            images, plant_labels, disease_labels, mixup_alpha
        )

        optimizer.zero_grad(set_to_none=True)

        with amp_ctx:
            plant_logits, disease_logits = model(images)
            if lam < 1.0:
                loss, pl, dl = _mixup_loss(plant_logits, disease_logits, yp, yd, yp2, yd2, lam, cfg_loss)
            else:
                loss, pl, dl = _compute_loss(plant_logits, disease_logits, yp, yd, cfg_loss)

        if amp_enabled:
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(optimizer)
            scaler.update()
        else:
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()

        if scheduler is not None:
            scheduler.step()

        bs = images.size(0)
        total_loss += loss.item() * bs
        plant_loss_sum += pl * bs
        disease_loss_sum += dl * bs

        # Accuracy only when no mixup (lam==1) to avoid ambiguity
        if lam == 1.0:
            plant_correct += (plant_logits.argmax(1) == plant_labels).sum().item()
            disease_correct += (disease_logits.argmax(1) == disease_labels).sum().item()
        n += bs

    metrics = {
        "train/loss": total_loss / n,
        "train/plant_loss": plant_loss_sum / n,
        "train/disease_loss": disease_loss_sum / n,
        "train/plant_acc": plant_correct / n,
        "train/disease_acc": disease_correct / n,
        "train/combined_acc": (plant_correct + disease_correct) / (2 * n),
    }
    return metrics


@torch.no_grad()
def validate(model, loader, cfg, device):
    model.eval()
    cfg_loss = cfg["training"]["loss"]
    amp_enabled = cfg["training"].get("amp", True)
    amp_ctx = autocast() if amp_enabled else nullcontext()

    total_loss = plant_loss_sum = disease_loss_sum = 0.0
    plant_correct = disease_correct = n = 0

    for images, plant_labels, disease_labels in loader:
        images = images.to(device, non_blocking=True)
        plant_labels = plant_labels.to(device, non_blocking=True)
        disease_labels = disease_labels.to(device, non_blocking=True)

        with amp_ctx:
            plant_logits, disease_logits = model(images)
            loss, pl, dl = _compute_loss(plant_logits, disease_logits, plant_labels, disease_labels, cfg_loss)

        bs = images.size(0)
        total_loss += loss.item() * bs
        plant_loss_sum += pl * bs
        disease_loss_sum += dl * bs
        plant_correct += (plant_logits.argmax(1) == plant_labels).sum().item()
        disease_correct += (disease_logits.argmax(1) == disease_labels).sum().item()
        n += bs

    metrics = {
        "val/loss": total_loss / n,
        "val/plant_loss": plant_loss_sum / n,
        "val/disease_loss": disease_loss_sum / n,
        "val/plant_acc": plant_correct / n,
        "val/disease_acc": disease_correct / n,
        "val/combined_acc": (plant_correct + disease_correct) / (2 * n),
    }
    return metrics


# ── Full training loop ────────────────────────────────────────────────────

def train(model, loaders, cfg, device):
    """
    Full training run.

    Args:
        model: nn.Module
        loaders: dict with keys "train" and "val"
        cfg: merged config dict (base.yaml + overrides)
        device: torch.device

    Returns:
        dict with best validation metrics and checkpoint path
    """
    set_seed(cfg.get("seed", 42), cfg.get("deterministic", True))

    # ── W&B init ──────────────────────────────────────────────────────────
    exp = cfg["experiment"]
    wandb.init(
        project=exp["project"],
        name=f"{exp['name']}_seed{cfg.get('seed', 42)}",
        config=cfg,
        tags=exp.get("tags", []),
        notes=exp.get("notes", ""),
    )
    wandb.config.update({"git_commit": get_git_hash()}, allow_val_change=True)

    # ── Optimizer & scheduler ─────────────────────────────────────────────
    opt_cfg = cfg["training"]["optimizer"]
    sched_cfg = cfg["training"]["scheduler"]
    train_cfg = cfg["training"]

    param_groups = _build_param_groups(model, opt_cfg, cfg["training"].get("llrd", {}))
    optimizer = torch.optim.AdamW(param_groups, weight_decay=opt_cfg["weight_decay"])

    steps_per_epoch = len(loaders["train"])
    total_steps = train_cfg["epochs"] * steps_per_epoch
    scheduler = torch.optim.lr_scheduler.OneCycleLR(
        optimizer,
        max_lr=[pg["lr"] for pg in param_groups],
        total_steps=total_steps,
        pct_start=sched_cfg.get("pct_start", 0.3),
        div_factor=sched_cfg.get("div_factor", 25.0),
        final_div_factor=sched_cfg.get("final_div_factor", 1e4),
    )

    scaler = GradScaler(enabled=train_cfg.get("amp", True))

    # ── Checkpoint setup ──────────────────────────────────────────────────
    ckpt_cfg = train_cfg["checkpoint"]
    save_dir = Path(ckpt_cfg["save_dir"])
    save_dir.mkdir(parents=True, exist_ok=True)
    best_metric = float("-inf") if ckpt_cfg["mode"] == "max" else float("inf")
    best_ckpt_path = None

    # ── CU tracking ───────────────────────────────────────────────────────
    cu_per_epoch = cfg.get("budget", {}).get("cu_estimate_per_epoch", 0.3)
    cu_used = 0.0

    # ── Training loop ─────────────────────────────────────────────────────
    for epoch in range(train_cfg["epochs"]):
        t0 = time.time()

        train_metrics = train_one_epoch(
            model, loaders["train"], optimizer, scheduler, scaler, cfg, device, epoch
        )
        val_metrics = validate(model, loaders["val"], cfg, device)

        epoch_time = time.time() - t0
        cu_used += cu_per_epoch

        log = {
            **train_metrics,
            **val_metrics,
            "epoch": epoch,
            "epoch_time_s": epoch_time,
            "cu_used": cu_used,
            "lr": optimizer.param_groups[0]["lr"],
        }
        wandb.log(log)

        # ── Checkpoint ────────────────────────────────────────────────────
        monitor_val = val_metrics[f"val/{ckpt_cfg['monitor'].replace('val_', '')}"]
        is_best = (
            monitor_val > best_metric if ckpt_cfg["mode"] == "max"
            else monitor_val < best_metric
        )
        if is_best:
            best_metric = monitor_val
            best_ckpt_path = save_dir / f"{exp['name']}_best.pth"
            torch.save(
                {
                    "model_state": model.state_dict(),
                    "epoch": epoch,
                    "val_plant_acc": val_metrics["val/plant_acc"],
                    "val_disease_acc": val_metrics["val/disease_acc"],
                    "val_combined_acc": val_metrics["val/combined_acc"],
                    "config": cfg,
                    "git_commit": get_git_hash(),
                },
                best_ckpt_path,
            )

        print(
            f"Epoch {epoch:03d} | "
            f"train_loss={train_metrics['train/loss']:.4f} | "
            f"val_plant={val_metrics['val/plant_acc']:.4f} | "
            f"val_disease={val_metrics['val/disease_acc']:.4f} | "
            f"CU≈{cu_used:.1f} | "
            f"{'★ best' if is_best else ''}"
        )

    wandb.summary["cu_used_total"] = cu_used
    wandb.summary["best_val_combined_acc"] = best_metric
    wandb.finish()

    return {
        "best_metric": best_metric,
        "best_ckpt_path": str(best_ckpt_path),
        "cu_used": cu_used,
    }


# ── Layer-wise LR decay (LLRD) ────────────────────────────────────────────

def _build_param_groups(model, opt_cfg, llrd_cfg):
    """
    Build parameter groups with layer-wise LR decay.

    Backbone layers closer to the stem get lower LR; the head gets full LR.
    Falls back to a single group if LLRD is disabled.
    """
    base_lr = opt_cfg["lr"]
    if not llrd_cfg.get("enabled", True):
        return [{"params": model.parameters(), "lr": base_lr}]

    decay = llrd_cfg.get("decay_rate", 0.75)

    # Separate backbone stages from head
    head_params, backbone_params = [], []
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        if "head" in name or "classifier" in name:
            head_params.append(param)
        else:
            backbone_params.append((name, param))

    # Group backbone by stage depth (stages 0-3 for ConvNeXt)
    stage_groups: dict[int, list] = {0: [], 1: [], 2: [], 3: []}
    ungrouped = []
    for name, param in backbone_params:
        placed = False
        for stage_idx in range(4):
            if f"stages.{stage_idx}" in name or f"stage{stage_idx}" in name:
                stage_groups[stage_idx].append(param)
                placed = True
                break
        if not placed:
            ungrouped.append(param)  # stem, norm layers

    # LRs: stem gets lowest, head gets highest
    # stages: 0 → decay^3, 1 → decay^2, 2 → decay^1, 3 → decay^0 (closest to head)
    groups = [
        {"params": ungrouped, "lr": base_lr * (decay ** 4)},
        {"params": stage_groups[0], "lr": base_lr * (decay ** 3)},
        {"params": stage_groups[1], "lr": base_lr * (decay ** 2)},
        {"params": stage_groups[2], "lr": base_lr * (decay ** 1)},
        {"params": stage_groups[3], "lr": base_lr * (decay ** 0)},
        {"params": head_params, "lr": base_lr},
    ]
    return [g for g in groups if g["params"]]
