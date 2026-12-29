"""OpenCV frame extraction and Pandas time-series alignment.

These helpers match the production preprocessing steps: decode camera
streams to tensors and join CAN-bus / IMU logs onto a common frame clock.

Real telemetry is messy. ``align_sensors_to_frames`` is defensive about the
failure modes we hit in production logs:

* irregular / mixed sample rates and timestamp jitter  -> time interpolation
* unsorted rows and duplicate timestamps               -> sort + mean-merge
* dropped cells (NaN) and non-numeric junk             -> per-channel interpolation
* a channel missing entirely (sensor offline)          -> nominal fill + flag
* physically impossible values (brake=1.7, speed<0)    -> clip + count
* the log not covering the whole video window          -> hold edge + flag

It also derives a *kinematic consistency* feature: the residual between the
wheel-speed derivative and the IMU longitudinal acceleration. Two healthy
sensors agree, so a large residual is the signature of a sensor
disagreement fault, independent of which sensor is wrong.
"""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from .generate_synthetic import SENSOR_COLUMNS

DERIVED_COLUMNS = ["speed_accel_residual", "sensor_missing"]
FEATURE_COLUMNS = SENSOR_COLUMNS + DERIVED_COLUMNS

# Value used when a channel is entirely absent. Chosen as "healthy nominal"
# so a dead channel is not mistaken for an anomaly by itself; the
# ``sensor_missing`` feature tells the model the value is imputed.
NOMINAL_VALUES = {
    "speed_mps": 15.0,
    "accel_x": 0.0,
    "accel_y": 0.0,
    "yaw_rate": 0.0,
    "steering": 0.0,
    "brake": 0.0,
    "throttle": 0.3,
    "gps_quality": 0.9,
    "camera_clarity": 0.9,
}

PHYSICAL_RANGES = {
    "speed_mps": (0.0, 90.0),
    "accel_x": (-15.0, 15.0),
    "accel_y": (-15.0, 15.0),
    "yaw_rate": (-3.0, 3.0),
    "steering": (-1.5, 1.5),
    "brake": (0.0, 1.0),
    "throttle": (0.0, 1.0),
    "gps_quality": (0.0, 1.0),
    "camera_clarity": (0.0, 1.0),
}


def extract_frames(
    video_path: str | Path,
    max_frames: int | None = None,
    size: int | None = None,
) -> np.ndarray:
    """Return uint8 frames as (T, H, W, C) BGR."""
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise FileNotFoundError(f"Cannot open video: {video_path}")
    frames: list[np.ndarray] = []
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            if size is not None:
                frame = cv2.resize(frame, (size, size), interpolation=cv2.INTER_AREA)
            frames.append(frame)
            if max_frames is not None and len(frames) >= max_frames:
                break
    finally:
        cap.release()
    if not frames:
        raise RuntimeError(f"No frames decoded from {video_path}")
    return np.stack(frames, axis=0)


def kinematic_residual(speed: np.ndarray, accel_x: np.ndarray, fps: float) -> np.ndarray:
    """Wheel-speed derivative minus IMU longitudinal acceleration (m/s^2).

    Uses a backward difference smoothed over two frames, i.e. dv/dt over an
    interval vs. the mean acceleration over that interval. A central
    difference lags at the abrupt end of a hard brake and would raise a false
    "disagreement" on a perfectly healthy emergency stop.
    """
    n = len(speed)
    if n < 2:
        return np.zeros(n, dtype=np.float32)
    dvdt = np.empty(n)
    dvdt[1:] = np.diff(speed) * fps
    dvdt[0] = dvdt[1]
    resid = dvdt - accel_x
    smoothed = np.convolve(resid, [0.5, 0.5], mode="full")[:n]
    smoothed[0] = resid[0]
    return smoothed.astype(np.float32)


def _load_raw(sensor_csv: str | Path | pd.DataFrame) -> pd.DataFrame:
    if isinstance(sensor_csv, pd.DataFrame):
        return sensor_csv.copy()
    return pd.read_csv(sensor_csv)


def align_sensors_to_frames(
    sensor_csv: str | Path | pd.DataFrame,
    n_frames: int,
    fps: float = 10.0,
    t0: float | None = None,
) -> pd.DataFrame:
    """Resample an irregular sensor log onto the video frame grid.

    Production logs arrived at mixed rates (IMU 50-100 Hz, GPS 1-10 Hz,
    camera 10-30 FPS). We interpolate every channel onto the camera clock.

    Returns a frame-aligned DataFrame with ``timestamp_s`` + FEATURE_COLUMNS.
    A data-quality report is attached as ``df.attrs["quality"]``.
    """
    raw = _load_raw(sensor_csv)
    n_raw = len(raw)
    if "timestamp_s" not in raw.columns:
        raw.insert(0, "timestamp_s", np.arange(len(raw)) / fps)

    raw["timestamp_s"] = pd.to_numeric(raw["timestamp_s"], errors="coerce")
    raw = raw.dropna(subset=["timestamp_s"])
    for col in SENSOR_COLUMNS:
        if col in raw.columns:
            raw[col] = pd.to_numeric(raw[col], errors="coerce")
    dup_count = int(raw["timestamp_s"].duplicated().sum())
    present = [c for c in SENSOR_COLUMNS if c in raw.columns]
    if len(raw):
        raw = raw.groupby("timestamp_s", as_index=False, sort=True)[present].mean()

    start = float(raw["timestamp_s"].iloc[0]) if (t0 is None and len(raw)) else float(t0 or 0.0)
    frame_ts = start + np.arange(n_frames) / fps
    tol = 1.5 / fps

    aligned = pd.DataFrame({"timestamp_s": frame_ts})
    missing_mask = np.zeros((n_frames, len(SENSOR_COLUMNS)), dtype=bool)
    missing_channels: list[str] = []
    clipped = 0
    ts_all = raw["timestamp_s"].to_numpy(dtype=np.float64) if len(raw) else np.empty(0)

    for j, col in enumerate(SENSOR_COLUMNS):
        vals = raw[col].to_numpy(dtype=np.float64) if col in raw.columns else np.empty(0)
        valid = ~np.isnan(vals) if vals.size else np.zeros(0, dtype=bool)
        if not valid.any():
            aligned[col] = NOMINAL_VALUES[col]
            missing_mask[:, j] = True
            missing_channels.append(col)
            continue
        vt, vv = ts_all[valid], vals[valid]
        series = np.interp(frame_ts, vt, vv)
        # A frame counts as "missing" for this channel if no real sample is nearby.
        idx = np.searchsorted(vt, frame_ts)
        left = vt[np.clip(idx - 1, 0, len(vt) - 1)]
        right = vt[np.clip(idx, 0, len(vt) - 1)]
        nearest = np.minimum(np.abs(left - frame_ts), np.abs(right - frame_ts))
        missing_mask[:, j] = nearest > tol
        lo, hi = PHYSICAL_RANGES[col]
        clipped += int(((series < lo) | (series > hi)).sum())
        aligned[col] = np.clip(series, lo, hi)

    resid = kinematic_residual(aligned["speed_mps"].to_numpy(), aligned["accel_x"].to_numpy(), fps)
    # The cross-check is only meaningful where BOTH sensors are real. An imputed
    # (dead) speed or IMU channel would otherwise masquerade as a disagreement.
    i_speed, i_accel = SENSOR_COLUMNS.index("speed_mps"), SENSOR_COLUMNS.index("accel_x")
    unknown = missing_mask[:, i_speed] | missing_mask[:, i_accel]
    unknown_prev = np.r_[unknown[:1], unknown[:-1]]  # residual at t uses frames t-1 and t
    resid[unknown | unknown_prev] = 0.0
    aligned["speed_accel_residual"] = resid
    aligned["sensor_missing"] = missing_mask.mean(axis=1).astype(np.float32)

    coverage = (float(ts_all.min()), float(ts_all.max())) if ts_all.size else (np.nan, np.nan)
    window_covered = bool(
        ts_all.size and coverage[0] <= frame_ts[0] + tol and coverage[1] >= frame_ts[-1] - tol
    )
    aligned.attrs["quality"] = {
        "n_raw_rows": int(n_raw),
        "duplicate_timestamps": dup_count,
        "missing_channels": missing_channels,
        "missing_fraction": float(missing_mask.mean()),
        "clipped_values": clipped,
        "window_covered": window_covered,
        "kinematic_check_available": bool(not unknown.all()),
        "max_abs_kinematic_residual": float(np.abs(aligned["speed_accel_residual"]).max()),
    }
    return aligned


def frames_to_tensor(frames_bgr: np.ndarray) -> np.ndarray:
    """BGR uint8 (T,H,W,C) -> float32 RGB (T,C,H,W) in [0, 1]."""
    rgb = frames_bgr[..., ::-1].astype(np.float32) / 255.0
    return np.ascontiguousarray(np.transpose(rgb, (0, 3, 1, 2)))
