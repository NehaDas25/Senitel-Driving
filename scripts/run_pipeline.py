#!/usr/bin/env python3
"""One cross-platform command: data -> train -> evaluate -> infer (Windows has no make)."""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import _bootstrap  # noqa: F401
import evaluate as evaluate_cli
import infer as infer_cli
import prepare_data as prepare_cli
import train as train_cli

from drive_sentinel.config import AppConfig


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/cpu_demo.yaml")
    parser.add_argument("--data", default="data/processed")
    parser.add_argument("--skip-data", action="store_true", help="reuse existing data")
    parser.add_argument("--index", type=int, default=0, help="test sequence to visualise")
    args = parser.parse_args(argv)
    cfg = AppConfig.from_yaml(args.config)
    ckpt = str(Path(cfg.train.checkpoint_dir) / "best.pt")
    reports = Path(cfg.train.reports_dir)
    manifest = str(Path(args.data) / "manifest_test.csv")

    t0 = time.perf_counter()
    if not args.skip_data:
        print("\n=== data ===")
        prepare_cli.main(["--config", args.config, "--out", args.data])
    print("\n=== train ===")
    train_cli.main(["--config", args.config, "--data", args.data])
    print("\n=== evaluate ===")
    evaluate_cli.main(
        ["--config", args.config, "--ckpt", ckpt, "--manifest", manifest, "--out", str(reports)]
    )
    print("\n=== infer ===")
    infer_cli.main(
        [
            "--ckpt", ckpt,
            "--manifest", manifest,
            "--index", str(args.index),
            "--out", str(reports / "attention_preview.png"),
        ]
    )
    print(f"\nPipeline finished in {time.perf_counter() - t0:.1f}s. Checkpoint: {ckpt}  Reports: {reports}")


if __name__ == "__main__":
    main()
