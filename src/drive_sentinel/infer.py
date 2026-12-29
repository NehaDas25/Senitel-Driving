"""Single-sequence and manifest inference with failure-mode diagnostics.

Besides the fused anomaly probability, every prediction reports:

* ``modality_scores``: the same model re-scored with only the camera and
  only the telemetry (possible because it was trained with modality dropout);
* ``modality_disagreement``: True when the camera-only and telemetry-only
  verdicts land on opposite sides of the threshold by a wide margin. That
  usually means one sensor is lying (occluded lens, frozen CAN value) or the
  event is only visible to one modality, so the clip should go to a human;
* ``sensor_consistency``: a physics cross-check between wheel speed and the
  IMU (d speed / dt vs accel_x). Healthy sensors agree, so a large residual
  is a sensor-disagreement fault;
* ``data_quality``: the alignment report (missing channels, clipped values,
  log coverage). Low-quality input lowers trust in the score.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch

from .config import resolve_device
from .data.dataset import TelemetrySequenceDataset
from .data.generate_synthetic import SENSOR_COLUMNS
from .data.preprocess import FEATURE_COLUMNS, align_sensors_to_frames
from .models.hybrid import HybridCNNRNN

DISAGREEMENT_MARGIN = 0.5
KINEMATIC_RESIDUAL_LIMIT = 3.0  # m/s^2 between d(speed)/dt and accel_x


def load_model(checkpoint: str | Path, device=None) -> tuple[HybridCNNRNN, dict]:
    device = device or resolve_device("auto")
    payload = torch.load(checkpoint, map_location=device, weights_only=False)
    if payload.get("format_version", 1) < 2:
        raise RuntimeError(
            f"{checkpoint} was written by DriveSentinel <1.1 (9 raw sensor inputs, no normalisation). "
            "Retrain with `python scripts/train.py` to produce a v2 checkpoint."
        )
    model = HybridCNNRNN(**payload["config"])
    model.load_state_dict(payload["model_state"])
    model.to(device).eval()
    return model, payload


def detect_dead_modalities(video: torch.Tensor, quality: dict | None = None) -> dict:
    """Flag inputs that carry no information, so they can be masked at serving.

    A camera is "dead" when most frames are black or flat (lens covered, feed
    frozen to a solid colour, decoder returning zeros). Telemetry is "dead"
    when every channel is missing from the log.
    """
    v = video.detach().float()
    if v.dim() == 5:
        v = v[0]
    per_frame_mean = v.mean(dim=(1, 2, 3))
    per_frame_std = v.std(dim=(1, 2, 3))
    dead_frames = (per_frame_mean < 0.03) | (per_frame_std < 0.01)
    camera_dead = bool(dead_frames.float().mean() >= 0.75)
    missing = (quality or {}).get("missing_channels", [])
    telemetry_dead = len(missing) == len(SENSOR_COLUMNS)
    return {"camera_dead": camera_dead, "telemetry_dead": telemetry_dead}


def sensor_consistency(sensors: torch.Tensor) -> dict:
    cols = {c: i for i, c in enumerate(FEATURE_COLUMNS)}
    s = sensors.detach().cpu().numpy()
    resid = np.abs(s[:, cols["speed_accel_residual"]])
    worst = int(resid.argmax())
    return {
        "max_speed_accel_residual": float(resid.max()),
        "worst_frame": worst,
        "imu_wheel_speed_disagree": bool(resid.max() > KINEMATIC_RESIDUAL_LIMIT),
        "mean_missing_fraction": float(s[:, cols["sensor_missing"]].mean()),
    }


@torch.no_grad()
def predict_sequence(
    model: HybridCNNRNN,
    video: torch.Tensor,
    sensors: torch.Tensor,
    device,
    threshold: float = 0.5,
    diagnostics: bool = True,
    quality: dict | None = None,
    auto_mask: bool = True,
    thresholds: dict | None = None,
) -> dict:
    """Score one window. ``quality`` is the alignment report (``df.attrs["quality"]``).

    With ``auto_mask`` a dead camera / dead telemetry stream is masked out, so
    the model takes the same path it was trained for under modality dropout
    instead of scoring black frames or imputed constants as if they were real.
    """
    if video.dim() == 4:
        video = video.unsqueeze(0)
    if sensors.dim() == 2:
        sensors = sensors.unsqueeze(0)
    video, sensors = video.to(device), sensors.to(device)
    dead = detect_dead_modalities(video, quality)
    mask = torch.ones(1, 2, device=device)
    if auto_mask and len(model.modalities) == 2 and not (dead["camera_dead"] and dead["telemetry_dead"]):
        if dead["camera_dead"]:
            mask[0, 0] = 0.0
        if dead["telemetry_dead"]:
            mask[0, 1] = 0.0
    thresholds = thresholds or {}
    # Degraded (single-modality) scoring uses the threshold calibrated for that mode.
    if mask[0, 0] == 0:
        threshold = thresholds.get("telemetry_only", threshold)
    elif mask[0, 1] == 0:
        threshold = thresholds.get("camera_only", threshold)
    logits, attn = model(video, sensors, return_attention=True, modality_mask=mask)
    prob = float(torch.sigmoid(logits)[0].cpu())
    result = {
        "anomaly_probability": prob,
        "threshold": float(threshold),
        "predicted_label": int(prob >= threshold),
        "attention_weights": [round(float(a), 4) for a in attn[0].cpu()],
        "peak_attention_frame": int(attn[0].argmax()),
        "modalities_used": [m for m, k in zip(("video", "sensors"), mask[0].tolist()) if k > 0],
    }
    if not diagnostics:
        return result

    scores = {}
    if len(model.modalities) == 2:
        for name, m in (("camera_only", (1.0, 0.0)), ("telemetry_only", (0.0, 1.0))):
            mask = torch.tensor([m], device=device)
            scores[name] = float(torch.sigmoid(model(video, sensors, modality_mask=mask))[0].cpu())
        gap = abs(scores["camera_only"] - scores["telemetry_only"])
        cam_flag = scores["camera_only"] >= thresholds.get("camera_only", threshold)
        tel_flag = scores["telemetry_only"] >= thresholds.get("telemetry_only", threshold)
        disagree = bool(cam_flag != tel_flag and gap >= DISAGREEMENT_MARGIN)
    else:
        gap, disagree = 0.0, False
    consistency = sensor_consistency(sensors[0])

    q = quality or {}
    reasons = []
    if dead["camera_dead"]:
        reasons.append("camera feed is black/flat; scored on telemetry only")
    if dead["telemetry_dead"]:
        reasons.append("no telemetry channels in the log; scored on camera only")
    if disagree and not (dead["camera_dead"] or dead["telemetry_dead"]):
        louder = "camera" if cam_flag else "telemetry"
        reasons.append(f"cross-modal disagreement: only the {louder} sees an anomaly")
    if consistency["imu_wheel_speed_disagree"]:
        reasons.append("wheel speed and IMU acceleration contradict each other")
    if q.get("missing_channels") and not dead["telemetry_dead"]:
        reasons.append(f"sensor channel(s) offline, imputed: {', '.join(q['missing_channels'])}")
    elif consistency["mean_missing_fraction"] >= 0.1:
        reasons.append("telemetry has large gaps (imputed values)")
    if q and not q.get("window_covered", True):
        reasons.append("sensor log does not cover the whole video window (check clock offset)")
    if q.get("clipped_values", 0) > 0:
        reasons.append(f"{q['clipped_values']} physically impossible value(s) clipped")
    if q.get("video_fps_mismatch"):
        reasons.append(f"video fps {q.get('video_fps')} differs from the model's training fps")
    borderline = abs(prob - threshold) < 0.1
    if borderline:
        reasons.append(f"score {prob:.2f} is within 0.1 of the threshold {threshold:.2f}")
    result.update(
        {
            "modality_scores": scores,
            "modality_gap": round(gap, 4),
            "modality_disagreement": disagree,
            "dead_modalities": dead,
            "sensor_consistency": consistency,
            "needs_review": bool(reasons),
            "review_reasons": reasons,
        }
    )
    return result


def predict_from_manifest(
    checkpoint: str | Path,
    manifest_csv: str | Path,
    index: int = 0,
    threshold: float | None = None,
    model_and_payload: tuple[HybridCNNRNN, dict] | None = None,
) -> tuple[dict, dict]:
    """Returns (result, item). Reuses an already-loaded model if given."""
    device = resolve_device("auto")
    model, payload = model_and_payload or load_model(checkpoint, device)
    device = next(model.parameters()).device
    dc = payload["data_config"]
    ds = TelemetrySequenceDataset(
        manifest_csv, dc["sequence_length"], dc["frame_size"], fps=dc["fps"], cache=False
    )
    item = ds[index]
    sensor_path = ds.manifest.iloc[index]["sensor_path"]
    quality = align_sensors_to_frames(sensor_path, n_frames=dc["sequence_length"], fps=dc["fps"]).attrs["quality"]
    t = payload.get("threshold", 0.5) if threshold is None else threshold
    result = predict_sequence(
        model, item["video"], item["sensors"], device, t, quality=quality, thresholds=payload.get("thresholds")
    )
    result.update(
        {
            "sequence_id": item["sequence_id"],
            "ground_truth_label": int(item["label"].item()),
            "anomaly_type": item["anomaly_type"],
            "data_quality": quality,
        }
    )
    return result, item
