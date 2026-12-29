"""Training loop for the hybrid CNN-RNN."""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR
from tqdm import tqdm

from . import __version__
from .config import AppConfig, apply_cpu_budget, peak_memory_mb, resolve_device, seed_everything
from .data.dataset import make_loader
from .data.preprocess import FEATURE_COLUMNS
from .evaluate import (
    binary_metrics,
    calibrate_thresholds,
    full_report,
    predict_loader,
    save_curves,
    strip_arrays,
)
from .models.hybrid import HybridCNNRNN


def model_kwargs(cfg: AppConfig) -> dict:
    return {
        "backbone": cfg.model.backbone,
        "visual_embed_dim": cfg.model.visual_embed_dim,
        "sensor_dim": len(FEATURE_COLUMNS),
        "sensor_embed_dim": cfg.model.sensor_embed_dim,
        "hidden_dim": cfg.model.hidden_dim,
        "lstm_layers": cfg.model.lstm_layers,
        "dropout": cfg.model.dropout,
        "bidirectional": cfg.model.bidirectional,
        "attention_heads": cfg.model.attention_heads,
        "modalities": list(cfg.model.modalities),
    }


def build_model(cfg: AppConfig) -> HybridCNNRNN:
    return HybridCNNRNN(**model_kwargs(cfg))


def sensor_stats(loader) -> tuple[torch.Tensor, torch.Tensor]:
    xs = torch.cat([b["sensors"].reshape(-1, b["sensors"].shape[-1]) for b in loader], dim=0)
    return xs.mean(0), xs.std(0)


def modality_dropout_mask(batch_size: int, p: float, allowed: tuple[str, ...], gen: torch.Generator):
    """Blank exactly one modality for a random p-fraction of samples (never both)."""
    mask = torch.ones(batch_size, 2)
    if p <= 0 or len(allowed) < 2:
        return mask
    drop = torch.rand(batch_size, generator=gen) < p
    which = torch.randint(0, 2, (batch_size,), generator=gen)
    mask[drop, which[drop]] = 0.0
    return mask


@torch.no_grad()
def _val_loss(model, loader, criterion, device) -> float:
    model.eval()
    total, n = 0.0, 0
    for b in loader:
        logits = model(b["video"].to(device), b["sensors"].to(device))
        total += float(criterion(logits, b["label"].to(device))) * len(b["label"])
        n += len(b["label"])
    return total / max(1, n)


def train(cfg: AppConfig, data_root: str | Path = "data/processed", verbose: bool = True) -> dict:
    threads = apply_cpu_budget(cfg.train.num_threads)
    seed_everything(cfg.train.seed)
    device = resolve_device(cfg.train.device)
    data_root = Path(data_root)
    common = {
        "batch_size": cfg.train.batch_size,
        "sequence_length": cfg.data.sequence_length,
        "frame_size": cfg.data.frame_size,
        "num_workers": cfg.train.num_workers,
        "fps": cfg.data.fps,
    }
    train_loader = make_loader(data_root / "manifest_train.csv", shuffle=True, seed=cfg.train.seed, **common)
    val_loader = make_loader(data_root / "manifest_val.csv", shuffle=False, **common)
    test_loader = make_loader(data_root / "manifest_test.csv", shuffle=False, **common)

    model = build_model(cfg)
    mean, std = sensor_stats(train_loader)
    model.set_sensor_stats(mean, std)
    model.to(device)

    opt = AdamW(model.parameters(), lr=cfg.train.lr, weight_decay=cfg.train.weight_decay)
    sched = CosineAnnealingLR(opt, T_max=max(1, cfg.train.epochs))
    # Anomalies are the costly class; mild positive weighting.
    criterion = nn.BCEWithLogitsLoss(pos_weight=torch.tensor([cfg.train.pos_weight], device=device))
    gen = torch.Generator().manual_seed(cfg.train.seed)

    ckpt_dir = Path(cfg.train.checkpoint_dir)
    reports_dir = Path(cfg.train.reports_dir)
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    reports_dir.mkdir(parents=True, exist_ok=True)
    best_path = ckpt_dir / "best.pt"
    # Weights-only snapshot during training; best.pt is written once, complete, at the end.
    tmp_path = ckpt_dir / ".best_epoch.tmp.pt"

    if verbose:
        print(
            f"device={device} threads={threads} modalities={list(cfg.model.modalities)} "
            f"train={len(train_loader.dataset)} val={len(val_loader.dataset)} test={len(test_loader.dataset)}"
        )

    history, best_val_loss = [], float("inf")
    t_start = time.perf_counter()
    for epoch in range(1, cfg.train.epochs + 1):
        model.train()
        running, n, t0 = 0.0, 0, time.perf_counter()
        show_bar = verbose and sys.stderr.isatty()
        pbar = tqdm(train_loader, desc=f"epoch {epoch}/{cfg.train.epochs}", disable=not show_bar, leave=False)
        for batch in pbar:
            video = batch["video"].to(device)
            sensors = batch["sensors"].to(device)
            labels = batch["label"].to(device)
            mask = modality_dropout_mask(len(labels), cfg.model.modality_dropout, cfg.model.modalities, gen)
            opt.zero_grad(set_to_none=True)
            loss = criterion(model(video, sensors, modality_mask=mask.to(device)), labels)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            running += float(loss.item()) * len(labels)
            n += len(labels)
            pbar.set_postfix(loss=f"{loss.item():.3f}")
        sched.step()

        val_loss = _val_loss(model, val_loader, criterion, device)
        val_pred = predict_loader(model, val_loader, device)
        vm = binary_metrics(val_pred["y_true"], val_pred["y_prob"], 0.5)
        row = {
            "epoch": epoch,
            "train_loss": running / max(1, n),
            "val_loss": val_loss,
            "val_f1": vm["f1"],
            "val_auroc": vm["auroc"],
            "epoch_seconds": round(time.perf_counter() - t0, 2),
        }
        history.append(row)
        improved = val_loss < best_val_loss
        if verbose:
            print(
                f"epoch {epoch}: train_loss={row['train_loss']:.3f} val_loss={val_loss:.3f} "
                f"val_f1={vm['f1']:.3f} val_auroc={vm['auroc']:.3f} ({row['epoch_seconds']}s)"
                + ("  *" if improved else "")
            )
        if improved:
            best_val_loss = val_loss
            torch.save({"model_state": model.state_dict(), "epoch": epoch}, tmp_path)

    # Reload best weights, tune threshold on val, report on test.
    model.load_state_dict(torch.load(tmp_path, map_location=device, weights_only=True)["model_state"])
    thresholds = calibrate_thresholds(model, val_loader, device)
    threshold = thresholds["fusion"]
    val_pred = predict_loader(model, val_loader, device)
    val_metrics = binary_metrics(val_pred["y_true"], val_pred["y_prob"], threshold)
    test_report = full_report(model, test_loader, device, threshold, thresholds)
    save_curves(test_report, reports_dir, threshold)

    payload = {
        "format_version": 2,
        "drive_sentinel_version": __version__,
        "model_state": model.state_dict(),
        "config": model_kwargs(cfg),
        "data_config": {
            "sequence_length": cfg.data.sequence_length,
            "frame_size": cfg.data.frame_size,
            "fps": cfg.data.fps,
            "feature_columns": FEATURE_COLUMNS,
        },
        "threshold": threshold,
        "thresholds": thresholds,
        "val_metrics": val_metrics,
        "best_epoch": int(min(history, key=lambda r: r["val_loss"])["epoch"]),
    }
    torch.save(payload, best_path)
    tmp_path.unlink(missing_ok=True)

    summary = {
        "drive_sentinel_version": __version__,
        "config": cfg.to_dict(),
        "device": str(device),
        "torch_threads": threads,
        "train_seconds": round(time.perf_counter() - t_start, 1),
        "peak_memory_mb": round(peak_memory_mb() or 0.0),
        "best_epoch": payload["best_epoch"],
        "threshold": threshold,
        "thresholds": thresholds,
        "val": val_metrics,
        "history": history,
        "test": strip_arrays(test_report),
    }
    (reports_dir / "metrics.json").write_text(json.dumps(summary, indent=2, default=_json_default))
    if verbose:
        t = summary["test"]["at_tuned_threshold"]
        print(f"Wrote {best_path} and {reports_dir / 'metrics.json'}")
        print(f"Peak memory: {summary['peak_memory_mb']} MB, training time: {summary['train_seconds']}s")
        print(
            f"TEST @t={threshold:.3f}: acc={t['accuracy']:.3f} f1={t['f1']:.3f} "
            f"recall={t['recall']:.3f} auroc={t['auroc']:.3f}"
        )
    return summary


def _json_default(o):
    if isinstance(o, (np.floating, np.integer)):
        return o.item()
    raise TypeError(type(o))
