#!/usr/bin/env python3
"""Generate synthetic multimodal sequences (train/val/test) for the pipeline."""

from __future__ import annotations

import argparse
from pathlib import Path

import _bootstrap  # noqa: F401

from drive_sentinel.config import AppConfig
from drive_sentinel.data.generate_synthetic import generate_dataset


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("--out", default="data/processed")
    args = parser.parse_args(argv)
    cfg = AppConfig.from_yaml(args.config)
    out = Path(args.out)
    print("Generating synthetic train/val/test sequences under", out)
    splits = [
        ("train", cfg.data.train_sequences),
        ("val", cfg.data.val_sequences),
        ("test", cfg.data.test_sequences),
    ]
    for offset, (split, n) in enumerate(splits):
        m = generate_dataset(
            out,
            n_sequences=n,
            seq_len=cfg.data.sequence_length,
            frame_size=cfg.data.frame_size,
            anomaly_rate=cfg.data.anomaly_rate,
            seed=cfg.data.seed + offset,
            split=split,
            fps=cfg.data.fps,
        )
        print(f"  {split:5s}: {len(m):4d} sequences, anomaly rate {m['label'].mean():.2f}")


if __name__ == "__main__":
    main()
