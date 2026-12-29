"""YAML-backed experiment configuration + CPU budgeting."""

from __future__ import annotations

import os
import random
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import yaml


@dataclass
class DataConfig:
    sequence_length: int = 8
    frame_size: int = 64
    sensor_dim: int = 9  # raw telemetry channels; derived features are appended on top
    fps: int = 10
    train_sequences: int = 240
    val_sequences: int = 60
    test_sequences: int = 60
    anomaly_rate: float = 0.35
    seed: int = 42


@dataclass
class ModelConfig:
    backbone: str = "resnet18_lite"  # resnet18_lite | resnet50
    visual_embed_dim: int = 128
    sensor_embed_dim: int = 64
    hidden_dim: int = 128
    lstm_layers: int = 1
    dropout: float = 0.25
    bidirectional: bool = False
    attention_heads: int = 1
    # Probability of blanking one whole modality per training sample. Teaches the
    # model to survive a dead camera or a dropped CAN bus, and makes the
    # per-modality scores used for disagreement detection meaningful.
    modality_dropout: float = 0.15
    # Which inputs the model is allowed to see: used by the ablation runner.
    modalities: tuple[str, ...] = ("video", "sensors")


@dataclass
class TrainConfig:
    epochs: int = 8
    batch_size: int = 8
    lr: float = 1e-3
    weight_decay: float = 1e-4
    num_workers: int = 0
    num_threads: int = 0  # 0 => auto (half the logical cores, overridable by env)
    device: str = "auto"
    seed: int = 42
    pos_weight: float = 1.4
    checkpoint_dir: str = "checkpoints"
    reports_dir: str = "reports"


@dataclass
class AppConfig:
    data: DataConfig = field(default_factory=DataConfig)
    model: ModelConfig = field(default_factory=ModelConfig)
    train: TrainConfig = field(default_factory=TrainConfig)

    @classmethod
    def from_yaml(cls, path: str | Path) -> AppConfig:
        raw: dict[str, Any] = yaml.safe_load(Path(path).read_text()) or {}
        model_raw = dict(raw.get("model", {}))
        if "modalities" in model_raw:
            model_raw["modalities"] = tuple(model_raw["modalities"])
        return cls(
            data=DataConfig(**raw.get("data", {})),
            model=ModelConfig(**model_raw),
            train=TrainConfig(**raw.get("train", {})),
        )

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["model"]["modalities"] = list(self.model.modalities)
        return d


def cpu_thread_budget(requested: int = 0) -> int:
    """How many intra-op threads torch may use.

    Priority: env DRIVESENTINEL_NUM_THREADS > explicit request > half the cores.
    Leaving half the machine free keeps a laptop responsive and lets parallel
    jobs (ablation workers) share cores without oversubscription.
    """
    env = os.environ.get("DRIVESENTINEL_NUM_THREADS")
    if env and env.strip().isdigit() and int(env) > 0:
        return int(env)
    if requested and requested > 0:
        return requested
    return max(1, (os.cpu_count() or 2) // 2)


def available_memory_gb() -> float | None:
    """Free physical RAM in GB, or None if it can't be determined (no extra deps)."""
    try:
        import psutil  # optional

        return psutil.virtual_memory().available / 1e9
    except Exception:
        pass
    try:
        if os.name == "nt":
            import ctypes

            class _MemStatus(ctypes.Structure):
                _fields_ = [
                    ("dwLength", ctypes.c_ulong),
                    ("dwMemoryLoad", ctypes.c_ulong),
                    ("ullTotalPhys", ctypes.c_ulonglong),
                    ("ullAvailPhys", ctypes.c_ulonglong),
                    ("ullTotalPageFile", ctypes.c_ulonglong),
                    ("ullAvailPageFile", ctypes.c_ulonglong),
                    ("ullTotalVirtual", ctypes.c_ulonglong),
                    ("ullAvailVirtual", ctypes.c_ulonglong),
                    ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
                ]

            stat = _MemStatus()
            stat.dwLength = ctypes.sizeof(_MemStatus)
            if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(stat)):
                return stat.ullAvailPhys / 1e9
            return None
        with open("/proc/meminfo") as fh:
            for line in fh:
                if line.startswith("MemAvailable:"):
                    return int(line.split()[1]) * 1024 / 1e9
    except Exception:
        return None
    return None


def peak_memory_mb() -> float | None:
    """Peak resident memory of this process in MB (Windows, Linux, macOS; no extra deps)."""
    try:
        if os.name == "nt":
            import ctypes
            from ctypes import wintypes

            class _PMC(ctypes.Structure):
                _fields_ = [
                    ("cb", wintypes.DWORD),
                    ("PageFaultCount", wintypes.DWORD),
                    ("PeakWorkingSetSize", ctypes.c_size_t),
                    ("WorkingSetSize", ctypes.c_size_t),
                    ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                    ("PagefileUsage", ctypes.c_size_t),
                    ("PeakPagefileUsage", ctypes.c_size_t),
                ]

            k32 = ctypes.windll.kernel32
            # Declare types: the process pseudo-handle is 64-bit and the default int would truncate it.
            k32.GetCurrentProcess.restype = wintypes.HANDLE
            k32.K32GetProcessMemoryInfo.argtypes = [wintypes.HANDLE, ctypes.POINTER(_PMC), wintypes.DWORD]
            k32.K32GetProcessMemoryInfo.restype = wintypes.BOOL
            pmc = _PMC()
            pmc.cb = ctypes.sizeof(_PMC)
            if k32.K32GetProcessMemoryInfo(k32.GetCurrentProcess(), ctypes.byref(pmc), pmc.cb):
                return pmc.PeakWorkingSetSize / 1e6
            return None
        import resource
        import sys

        peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        return peak / 1e6 if sys.platform == "darwin" else peak / 1e3  # bytes on macOS, KB on Linux
    except Exception:
        return None


def apply_cpu_budget(requested: int = 0) -> int:
    import torch

    n = cpu_thread_budget(requested)
    torch.set_num_threads(n)
    try:
        torch.set_num_interop_threads(1)
    except RuntimeError:
        pass  # already set once in this process
    try:
        import cv2

        cv2.setNumThreads(1)
    except Exception:  # pragma: no cover - cv2 optional at this point
        pass
    return n


def seed_everything(seed: int) -> None:
    import numpy as np
    import torch

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def resolve_device(preference: str = "auto"):
    import torch

    if preference in ("cuda", "auto") and torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")
