"""PyTorch dataset over aligned video + sensor sequences."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, Dataset

from .preprocess import FEATURE_COLUMNS, align_sensors_to_frames, extract_frames


def _resolve(path: str, root: Path | None) -> Path:
    p = Path(path)
    if p.is_absolute() or p.exists() or root is None:
        return p
    return root / p


class TelemetrySequenceDataset(Dataset):
    """One item = one window of camera frames + frame-aligned telemetry.

    Reads ``frame_path`` (.npy stack) when available, otherwise decodes
    ``video_path`` with OpenCV, so real camera files work unchanged.
    Items are cached after the first read (sequences are small, and repeated
    CSV parsing is the dominant CPU cost on a laptop).
    """

    def __init__(
        self,
        manifest_csv: str | Path,
        sequence_length: int = 8,
        frame_size: int = 64,
        fps: float = 10.0,
        cache: bool = True,
        root: str | Path | None = None,
    ) -> None:
        self.manifest = pd.read_csv(manifest_csv, keep_default_na=False)
        self.sequence_length = sequence_length
        self.frame_size = frame_size
        self.fps = fps
        self.cache = cache
        self.root = Path(root) if root else None
        self._cache: dict[int, dict] = {}

    def __len__(self) -> int:
        return len(self.manifest)

    def _load_frames(self, row: pd.Series) -> np.ndarray:
        frame_path = str(row.get("frame_path", "") or "")
        if frame_path and _resolve(frame_path, self.root).exists():
            frames = np.load(_resolve(frame_path, self.root))
            if frames.shape[1] != self.frame_size or frames.shape[2] != self.frame_size:
                frames = np.stack(
                    [cv2.resize(f, (self.frame_size, self.frame_size), interpolation=cv2.INTER_AREA) for f in frames]
                )
        else:
            frames = extract_frames(
                _resolve(str(row["video_path"]), self.root), max_frames=self.sequence_length, size=self.frame_size
            )
        if frames.shape[0] < self.sequence_length:
            pad = np.repeat(frames[-1:], self.sequence_length - frames.shape[0], axis=0)
            frames = np.concatenate([frames, pad], axis=0)
        return frames[: self.sequence_length]

    def _build(self, idx: int) -> dict:
        row = self.manifest.iloc[idx]
        frames = self._load_frames(row)
        aligned = align_sensors_to_frames(
            _resolve(str(row["sensor_path"]), self.root), n_frames=frames.shape[0], fps=self.fps
        )
        # Keep video as uint8 RGB (T,C,H,W): 4x smaller than float32 in the cache.
        rgb_chw = np.ascontiguousarray(frames[..., ::-1].transpose(0, 3, 1, 2))
        return {
            "video_u8": torch.from_numpy(rgb_chw),
            "sensors": torch.from_numpy(aligned[FEATURE_COLUMNS].to_numpy(dtype=np.float32)),
            "label": torch.tensor(float(row["label"]), dtype=torch.float32),
            "sequence_id": str(row["sequence_id"]),
            "anomaly_type": str(row["anomaly_type"]),
        }

    def __getitem__(self, idx: int) -> dict:
        raw = self._cache.get(idx)
        if raw is None:
            raw = self._build(idx)
            if self.cache:
                self._cache[idx] = raw
        item = {k: v for k, v in raw.items() if k != "video_u8"}
        # Same values as frames_to_tensor: float32 RGB in [0, 1], built per access.
        item["video"] = raw["video_u8"].float().div_(255.0)
        return item


def make_loader(
    manifest_csv: str | Path,
    batch_size: int,
    sequence_length: int,
    frame_size: int,
    shuffle: bool,
    num_workers: int = 0,
    fps: float = 10.0,
    seed: int | None = None,
) -> DataLoader:
    ds = TelemetrySequenceDataset(manifest_csv, sequence_length, frame_size, fps=fps)
    generator = torch.Generator().manual_seed(seed) if seed is not None else None
    return DataLoader(
        ds,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        drop_last=False,
        generator=generator,
        persistent_workers=num_workers > 0,
    )
