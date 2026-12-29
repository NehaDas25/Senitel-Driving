#!/usr/bin/env python3
"""Modality ablation: train fusion / camera-only / telemetry-only in parallel.

Answers "does fusion actually help, and which anomaly families need which
sensor?" Each variant runs in its own worker process. The CPU budget is
split so that ``workers x threads_per_worker <= max_cpu_fraction x cores``,
meaning the laptop never runs more busy threads than the budget allows.

    python scripts/ablate.py --config configs/cpu_demo.yaml --max-cpu-fraction 0.5
"""

from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import _bootstrap  # noqa: F401

VARIANTS = {
    "fusion": ("video", "sensors"),
    "camera_only": ("video",),
    "telemetry_only": ("sensors",),
}


def plan_budget(
    n_jobs: int,
    max_cpu_fraction: float,
    cores: int | None = None,
    free_gb: float | None = None,
    mem_per_worker_gb: float = 1.0,
) -> tuple[int, int]:
    """Return (workers, threads_per_worker) that respect the CPU *and* RAM budget.

    Each worker holds its own torch runtime plus an in-memory dataset cache, so
    on an 8 GB laptop RAM, not cores, is usually the binding limit. At most
    half of the currently free RAM is planned for workers.
    """
    cores = cores or os.cpu_count() or 2
    budget = max(1, int(cores * max_cpu_fraction))
    workers = max(1, min(n_jobs, budget))
    if free_gb is not None:
        workers = max(1, min(workers, int((free_gb * 0.5) // mem_per_worker_gb)))
    threads = max(1, budget // workers)
    return workers, threads


def _run_variant(name: str, modalities: tuple[str, ...], config: str, data: str, out_root: str,
                 threads: int, epochs: int | None) -> dict:
    # Pin threads before torch spins up its pool in this fresh (spawned) process.
    os.environ["DRIVESENTINEL_NUM_THREADS"] = str(threads)
    os.environ["OMP_NUM_THREADS"] = str(threads)
    from drive_sentinel.config import AppConfig
    from drive_sentinel.train import train

    cfg = AppConfig.from_yaml(config)
    cfg.model.modalities = modalities
    cfg.train.num_threads = threads
    if epochs:
        cfg.train.epochs = epochs
    cfg.train.checkpoint_dir = str(Path(out_root) / name / "checkpoints")
    cfg.train.reports_dir = str(Path(out_root) / name / "reports")
    summary = train(cfg, data_root=data, verbose=False)
    t = summary["test"]
    return {
        "variant": name,
        "modalities": list(modalities),
        "threads": threads,
        "train_seconds": summary["train_seconds"],
        "peak_memory_mb": summary.get("peak_memory_mb"),
        "threshold": summary["threshold"],
        "test": t["at_tuned_threshold"],
        "per_anomaly_type": t["per_anomaly_type"],
    }


def _plot(results: list[dict], out: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np

    kinds = [k for k in results[0]["per_anomaly_type"] if k != "false_alarm_rate"]
    kinds.append("false_alarm_rate")
    fig, ax = plt.subplots(figsize=(10, 3.8))
    x = np.arange(len(kinds))
    colors = {"fusion": "#1f6feb", "camera_only": "#d29922", "telemetry_only": "#238636"}
    w = 0.8 / len(results)
    for i, r in enumerate(results):
        vals = [r["per_anomaly_type"].get(k, {}).get("flag_rate", np.nan) for k in kinds]
        ax.bar(x + (i - (len(results) - 1) / 2) * w, vals, w, label=r["variant"], color=colors.get(r["variant"]))
    ax.set_xticks(x, [k.replace("_", "\n") for k in kinds], fontsize=8)
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("flag rate on test")
    ax.set_title("Which modality catches which anomaly? (false_alarm_rate: lower is better)")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.25, axis="y")
    fig.tight_layout()
    fig.savefig(out, dpi=140)
    plt.close(fig)


def main(argv: list[str] | None = None) -> list[dict]:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", default="configs/cpu_demo.yaml")
    parser.add_argument("--data", default="data/processed")
    parser.add_argument("--out", default="artifacts/ablation")
    parser.add_argument("--reports", default="reports", help="where ablation.json/png are written")
    parser.add_argument("--max-cpu-fraction", type=float, default=0.5)
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--max-workers", type=int, default=None, help="hard cap on parallel workers")
    parser.add_argument(
        "--mem-per-worker-gb", type=float, default=1.0, help="RAM planned per worker (cpu_demo peaks ~0.93 GB)"
    )
    parser.add_argument("--variants", nargs="+", default=list(VARIANTS), choices=list(VARIANTS))
    args = parser.parse_args(argv)

    from drive_sentinel.config import available_memory_gb

    free_gb = available_memory_gb()
    workers, threads = plan_budget(
        len(args.variants), args.max_cpu_fraction, free_gb=free_gb, mem_per_worker_gb=args.mem_per_worker_gb
    )
    if args.max_workers:
        workers = min(workers, args.max_workers)
        threads = max(1, int((os.cpu_count() or 2) * args.max_cpu_fraction) // workers)
    free_txt = f"{free_gb:.1f} GB free" if free_gb is not None else "free RAM unknown"
    print(
        f"Budget: {os.cpu_count()} cores x {args.max_cpu_fraction:.0%}, {free_txt} -> "
        f"{workers} worker(s) x {threads} thread(s)"
    )
    t0 = time.perf_counter()
    results: list[dict] = []
    ctx = mp.get_context("spawn")  # clean torch state per worker, same on Windows/Linux
    # A fresh process per variant returns its memory to the OS before the next one starts.
    pool_kwargs = {"max_tasks_per_child": 1} if sys.version_info >= (3, 11) else {}
    with ProcessPoolExecutor(max_workers=workers, mp_context=ctx, **pool_kwargs) as pool:
        futs = {
            pool.submit(_run_variant, v, VARIANTS[v], args.config, args.data, args.out, threads, args.epochs): v
            for v in args.variants
        }
        for fut in as_completed(futs):
            r = fut.result()
            results.append(r)
            m = r["test"]
            print(
                f"  {r['variant']:15s} f1={m['f1']:.3f} recall={m['recall']:.3f} "
                f"auroc={m['auroc']:.3f} ({r['train_seconds']}s, peak {r['peak_memory_mb']} MB)"
            )
    order = list(VARIANTS)
    results.sort(key=lambda r: order.index(r["variant"]))
    reports = Path(args.reports)
    reports.mkdir(parents=True, exist_ok=True)
    payload = {
        "config": args.config,
        "workers": workers,
        "threads_per_worker": threads,
        "free_gb_at_start": round(free_gb, 2) if free_gb is not None else None,
        "wall_seconds": round(time.perf_counter() - t0, 1),
        "results": results,
    }
    (reports / "ablation.json").write_text(json.dumps(payload, indent=2))
    _plot(results, reports / "ablation.png")
    print(f"Wrote {reports / 'ablation.json'} and {reports / 'ablation.png'} in {payload['wall_seconds']}s")
    return results


if __name__ == "__main__":
    main()
