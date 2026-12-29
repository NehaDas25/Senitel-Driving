"""Synthetic multimodal driving sequences.

Proprietary vehicle logs cannot be published. This generator reproduces the
*schema* and the *messiness* of the production data:

* camera at ``fps`` (default 10 FPS), telemetry logged at an irregular
  ~20 Hz with timestamp jitter and randomly dropped cells (NaN), so the
  Pandas alignment onto the camera clock does real work;
* kinematically consistent signals: wheel speed is the integral of the true
  longitudinal acceleration, and the IMU ``accel_x`` measures that same
  acceleration plus noise. A *sensor disagreement* is therefore a physical
  contradiction between two sensors, not a magic flag value;
* benign nuisances on **normal** windows (GPS dropouts in tunnels, sensor
  noise) so the model cannot shortcut on a single channel.

Anomaly families (mirrors real AV incident taxonomies):
  - hard_brake: strong, consistent deceleration + brake pedal + lead-car red cue
  - erratic_steer: high yaw / steering variance, lane wobble on camera
  - sensor_disagreement: wheel speed and IMU contradict each other
  - visual_occlusion: darkened / noisy camera, low clarity score
  - near_collision_kinematics: emergency decel + closing visual cue
"""

from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

SENSOR_COLUMNS = [
    "speed_mps",
    "accel_x",
    "accel_y",
    "yaw_rate",
    "steering",
    "brake",
    "throttle",
    "gps_quality",
    "camera_clarity",
]

ANOMALY_TYPES = [
    "hard_brake",
    "erratic_steer",
    "sensor_disagreement",
    "visual_occlusion",
    "near_collision_kinematics",
]

SENSOR_LOG_HZ = 20.0


def _draw_road_frame(
    rng: np.random.Generator,
    size: int,
    *,
    darken: float = 0.0,
    noise: float = 0.0,
    red_tint: float = 0.0,
    lane_wobble: float = 0.0,
) -> np.ndarray:
    """Cheap driving-scene proxy: sky band, asphalt, lane lines (BGR)."""
    img = np.zeros((size, size, 3), dtype=np.uint8)
    horizon = int(size * 0.38)
    img[:horizon] = (135 + rng.integers(-8, 9), 175 + rng.integers(-8, 9), 210)
    img[horizon:] = (55 + rng.integers(-6, 7), 55 + rng.integers(-6, 7), 58)

    mid = size // 2 + int(lane_wobble * size * 0.12)
    for y in range(horizon, size):
        t = (y - horizon) / max(1, size - horizon)
        half = int(6 + t * size * 0.22)
        x0, x1 = mid - half, mid + half
        cv2.line(img, (x0, y), (x0, y), (230, 230, 230), 1)
        cv2.line(img, (x1, y), (x1, y), (230, 230, 230), 1)
        if int(y * 0.2) % 8 < 4:
            cv2.line(img, (mid, y), (mid, y), (240, 220, 80), 1)

    if darken > 0:
        img = (img.astype(np.float32) * (1.0 - darken)).astype(np.uint8)
    if red_tint > 0:
        img = img.astype(np.float32)
        img[..., 2] = np.clip(img[..., 2] + 90 * red_tint, 0, 255)
        img = img.astype(np.uint8)
    if noise > 0:
        n = rng.normal(0, 40 * noise, img.shape).astype(np.float32)
        img = np.clip(img.astype(np.float32) + n, 0, 255).astype(np.uint8)
    return img


def generate_sequence(
    rng: np.random.Generator,
    seq_len: int,
    frame_size: int,
    anomalous: bool,
    anomaly_type: str | None,
    fps: float = 10.0,
) -> tuple[np.ndarray, np.ndarray, int, str]:
    """Return frames (T,H,W,3) BGR, clean sensors on the camera clock (T,9), label, kind."""
    dt = 1.0 / fps
    # Random onset and duration so the model cannot learn a fixed "event lives at
    # frames 2-6" position prior.
    min_len = max(2, seq_len // 3)
    start = int(rng.integers(1, max(2, seq_len - min_len + 1)))
    end = int(min(seq_len - 1, start + rng.integers(min_len - 1, max(min_len, seq_len - start))))
    kind = anomaly_type if anomalous else "normal"

    # Nuisances that also occur on normal windows.
    tunnel = rng.random() < 0.2
    tunnel_lo = int(rng.integers(0, max(1, seq_len - 2)))
    disagreement_mode = rng.choice(["wheel_slip", "imu_spike"])
    imu_sign = float(rng.choice([-1, 1]))  # a real IMU bias/mount fault keeps its sign over the event

    speed = float(rng.uniform(12.0, 25.0))
    phi = float(rng.uniform(0, 2 * np.pi))
    frames, rows = [], []
    for t in range(seq_len):
        in_event = anomalous and start <= t <= end
        phase = (t - start + 1) / max(1, end - start + 1) if in_event else 0.0
        visual = {"darken": 0.0, "noise": 0.0, "red_tint": 0.0, "lane_wobble": 0.0}

        true_accel = 0.6 * np.sin(t / 3.0 + phi) + rng.normal(0, 0.1)
        yaw = rng.normal(0.0, 0.03)
        steer = rng.normal(0.0, 0.04)
        lat = rng.normal(0.0, 0.08)
        brake = max(0.0, rng.normal(0.02, 0.02))
        throttle = float(np.clip(0.35 + rng.normal(0, 0.05), 0, 1))
        gps_q = float(np.clip(0.92 + rng.normal(0, 0.03), 0, 1))
        clarity = float(np.clip(0.9 + rng.normal(0, 0.04), 0, 1))
        wheel_offset = 0.0
        imu_offset = 0.0

        if tunnel and tunnel_lo <= t <= tunnel_lo + 2:
            gps_q = float(np.clip(rng.normal(0.3, 0.08), 0, 1))

        if in_event and kind == "hard_brake":
            true_accel = -6.0 * phase
            brake, throttle = 0.85 * phase, 0.03
            visual["red_tint"] = 0.55 * phase
        elif in_event and kind == "near_collision_kinematics":
            true_accel = -3.5 * phase
            brake = 0.7 * phase
            visual["red_tint"] = 0.35 * phase
            visual["noise"] = 0.2 * phase
        elif in_event and kind == "erratic_steer":
            yaw = rng.normal(0, 0.55) * phase
            steer = rng.normal(0, 0.7) * phase
            lat = rng.normal(0, 0.4) * phase
            visual["lane_wobble"] = 0.9 * phase
        elif in_event and kind == "sensor_disagreement":
            # Wheel speed and IMU stop telling the same story.
            if disagreement_mode == "wheel_slip":
                wheel_offset = 8.0 * phase
            else:
                imu_offset = imu_sign * 4.0 * phase
        elif in_event and kind == "visual_occlusion":
            visual["darken"] = 0.75 * phase
            visual["noise"] = 0.65 * phase
            clarity = float(np.clip(0.15 + rng.normal(0, 0.05), 0, 1))

        speed = max(0.5, speed + true_accel * dt)
        rows.append(
            [
                speed + wheel_offset + rng.normal(0, 0.08),
                true_accel + imu_offset + rng.normal(0, 0.15),
                lat,
                yaw,
                steer,
                brake,
                throttle,
                gps_q,
                clarity,
            ]
        )
        frames.append(_draw_road_frame(rng, frame_size, **visual))

    return (
        np.stack(frames, axis=0),
        np.asarray(rows, dtype=np.float32),
        int(anomalous),
        kind,
    )


def render_sensor_log(
    rng: np.random.Generator,
    sensors: np.ndarray,
    fps: float = 10.0,
    log_hz: float = SENSOR_LOG_HZ,
    jitter_s: float = 0.01,
    drop_rate: float = 0.03,
    channel_drop_prob: float = 0.06,
) -> pd.DataFrame:
    """Turn clean per-frame sensors into a realistic irregular CAN-style log.

    Samples at ``log_hz`` with timestamp jitter and randomly dropped cells.
    With probability ``channel_drop_prob`` one whole channel is offline for
    the window (a dead sensor), independent of the label, so the model sees
    imputed inputs during training.
    """
    dead = SENSOR_COLUMNS[int(rng.integers(len(SENSOR_COLUMNS)))] if rng.random() < channel_drop_prob else None
    seq_len = sensors.shape[0]
    frame_ts = np.arange(seq_len) / fps
    duration = frame_ts[-1]
    n = int(np.floor(duration * log_hz)) + 1
    ts = np.sort(np.clip(np.arange(n) / log_hz + rng.normal(0, jitter_s, n), 0, duration))
    data = {"timestamp_s": np.round(ts, 4)}
    for j, col in enumerate(SENSOR_COLUMNS):
        vals = np.interp(ts, frame_ts, sensors[:, j]).astype(np.float32)
        mask = rng.random(n) < drop_rate
        vals[mask] = np.nan
        if col == dead:
            vals[:] = np.nan
        data[col] = vals
    return pd.DataFrame(data)


def generate_dataset(
    out_dir: str | Path,
    n_sequences: int,
    seq_len: int = 8,
    frame_size: int = 64,
    anomaly_rate: float = 0.35,
    seed: int = 42,
    split: str = "train",
    sample_videos: int = 4,
    fps: float = 10.0,
) -> pd.DataFrame:
    """Write frame stacks (.npy) + irregular sensor csv + a few sample mp4s."""
    out = Path(out_dir)
    frame_dir = out / "frames" / split
    video_dir = out / "videos" / split
    sensor_dir = out / "sensors" / split
    for d in (frame_dir, video_dir, sensor_dir):
        d.mkdir(parents=True, exist_ok=True)

    split_offset = {"train": 0, "val": 1_000, "test": 2_000}.get(split, 3_000)
    rng = np.random.default_rng(seed + split_offset)
    rows = []
    for i in range(n_sequences):
        anomalous = bool(rng.random() < anomaly_rate)
        kind = str(rng.choice(ANOMALY_TYPES)) if anomalous else None
        frames, sensors, label, kind = generate_sequence(
            rng, seq_len, frame_size, anomalous, kind, fps=fps
        )
        frame_path = frame_dir / f"seq_{i:04d}.npy"
        np.save(frame_path, frames)

        video_stored = ""
        if i < sample_videos:
            vid_path = video_dir / f"seq_{i:04d}.mp4"
            writer = cv2.VideoWriter(
                str(vid_path), cv2.VideoWriter_fourcc(*"mp4v"), float(fps), (frame_size, frame_size)
            )
            for f in frames:
                writer.write(f)
            writer.release()
            video_stored = vid_path.as_posix()

        sensor_path = sensor_dir / f"seq_{i:04d}.csv"
        render_sensor_log(rng, sensors, fps=fps).to_csv(sensor_path, index=False)

        rows.append(
            {
                "sequence_id": f"seq_{i:04d}",
                "split": split,
                "frame_path": frame_path.as_posix(),
                "video_path": video_stored,
                "sensor_path": sensor_path.as_posix(),
                "label": label,
                "anomaly_type": kind,
                "n_frames": seq_len,
            }
        )

    manifest = pd.DataFrame(rows)
    manifest.to_csv(out / f"manifest_{split}.csv", index=False)
    (out / f"manifest_{split}.json").write_text(
        json.dumps(
            {
                "split": split,
                "n": n_sequences,
                "anomaly_rate_target": anomaly_rate,
                "anomaly_rate_actual": float(manifest["label"].mean()) if len(manifest) else 0.0,
                "class_counts": manifest["anomaly_type"].value_counts().to_dict(),
                "camera_fps": fps,
                "sensor_log_hz": SENSOR_LOG_HZ,
            },
            indent=2,
        )
    )
    return manifest
