#!/usr/bin/env python3
"""Score a checkpoint on a manifest: metrics, per-type recall, robustness, plots."""

from __future__ import annotations

import argparse
import json

import _bootstrap  # noqa: F401

from drive_sentinel.config import AppConfig, apply_cpu_budget, resolve_device
from drive_sentinel.data.dataset import make_loader
from drive_sentinel.evaluate import full_report, save_curves, strip_arrays
from drive_sentinel.infer import load_model


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("--ckpt", default=None, help="defaults to <train.checkpoint_dir>/best.pt")
    parser.add_argument("--manifest", default="data/processed/manifest_test.csv")
    parser.add_argument("--out", default=None, help="defaults to train.reports_dir")
    parser.add_argument("--threshold", type=float, default=None, help="defaults to the tuned threshold")
    args = parser.parse_args(argv)
    cfg = AppConfig.from_yaml(args.config)
    apply_cpu_budget(cfg.train.num_threads)
    device = resolve_device(cfg.train.device)
    ckpt = args.ckpt or f"{cfg.train.checkpoint_dir}/best.pt"
    out = args.out or cfg.train.reports_dir
    model, payload = load_model(ckpt, device)
    dc = payload["data_config"]
    loader = make_loader(
        args.manifest,
        batch_size=cfg.train.batch_size,
        sequence_length=dc["sequence_length"],
        frame_size=dc["frame_size"],
        fps=dc["fps"],
        shuffle=False,
    )
    threshold = payload.get("threshold", 0.5) if args.threshold is None else args.threshold
    report = full_report(model, loader, device, threshold, payload.get("thresholds"))
    save_curves(report, out, threshold)
    print(json.dumps(strip_arrays(report), indent=2))
    print("Wrote plots to", out)


if __name__ == "__main__":
    main()
