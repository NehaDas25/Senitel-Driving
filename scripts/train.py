#!/usr/bin/env python3
"""Train the DriveSentinel hybrid CNN-RNN."""

from __future__ import annotations

import argparse

import _bootstrap  # noqa: F401

from drive_sentinel.config import AppConfig
from drive_sentinel.train import train


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("--data", default="data/processed")
    parser.add_argument("--epochs", type=int, help="override train.epochs")
    args = parser.parse_args(argv)
    cfg = AppConfig.from_yaml(args.config)
    if args.epochs:
        cfg.train.epochs = args.epochs
    train(cfg, data_root=args.data)


if __name__ == "__main__":
    main()
