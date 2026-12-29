#!/usr/bin/env python3
"""Score one sequence from a manifest, print diagnostics JSON, save a review figure."""

from __future__ import annotations

import argparse
import json

import _bootstrap  # noqa: F401

from drive_sentinel.config import apply_cpu_budget, resolve_device
from drive_sentinel.infer import load_model, predict_from_manifest
from drive_sentinel.visualize import plot_attention_and_sensors


def main(argv: list[str] | None = None) -> dict:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ckpt", default="checkpoints/best.pt")
    parser.add_argument("--manifest", default="data/processed/manifest_test.csv")
    parser.add_argument("--index", type=int, default=0)
    parser.add_argument("--threshold", type=float, default=None)
    parser.add_argument("--out", default="reports/attention_preview.png")
    args = parser.parse_args(argv)
    apply_cpu_budget()
    loaded = load_model(args.ckpt, resolve_device("auto"))
    result, item = predict_from_manifest(
        args.ckpt, args.manifest, index=args.index, threshold=args.threshold, model_and_payload=loaded
    )
    print(json.dumps(result, indent=2))
    path = plot_attention_and_sensors(
        item["video"],
        item["sensors"],
        result["attention_weights"],
        args.out,
        title=(
            f"{result['sequence_id']} ({result['anomaly_type']})  gt={result['ground_truth_label']}  "
            f"p={result['anomaly_probability']:.2f}  t={result['threshold']:.2f}"
        ),
    )
    print("Wrote", path)
    return result


if __name__ == "__main__":
    main()
