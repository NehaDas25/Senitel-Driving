"""FastAPI inference service.

Run:
  uvicorn drive_sentinel.serving.app:app --host 0.0.0.0 --port 8080

POST /predict expects two multipart files: ``video`` (mp4) and ``sensors`` (csv).
"""

from __future__ import annotations

import os
import tempfile
from contextlib import asynccontextmanager
from pathlib import Path

import cv2
import numpy as np
import torch
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import JSONResponse

from drive_sentinel import __version__
from drive_sentinel.config import apply_cpu_budget
from drive_sentinel.data.preprocess import (
    FEATURE_COLUMNS,
    align_sensors_to_frames,
    extract_frames,
    frames_to_tensor,
)
from drive_sentinel.infer import load_model, predict_sequence

CHECKPOINT = os.environ.get("DRIVESENTINEL_CKPT", "checkpoints/best.pt")
MAX_UPLOAD_MB = float(os.environ.get("DRIVESENTINEL_MAX_UPLOAD_MB", "50"))

STATE: dict = {"model": None, "payload": None, "device": None, "error": None}


def load_state(checkpoint: str = CHECKPOINT) -> None:
    STATE.update(model=None, payload=None, device=None, error=None)
    if not Path(checkpoint).exists():
        STATE["error"] = f"checkpoint not found: {checkpoint}"
        return
    try:
        model, payload = load_model(checkpoint, torch.device("cpu"))
    except Exception as exc:  # surface in /health instead of crashing the pod
        STATE["error"] = f"failed to load checkpoint: {exc}"
        return
    STATE.update(model=model, payload=payload, device=torch.device("cpu"))


@asynccontextmanager
async def lifespan(_: FastAPI):
    apply_cpu_budget()
    load_state()
    yield


app = FastAPI(title="DriveSentinel", version=__version__, lifespan=lifespan)


@app.get("/health")
def health():
    """200 only when a model is loaded, so container healthchecks catch a missing checkpoint."""
    payload = STATE["payload"] or {}
    loaded = STATE["model"] is not None
    body = {
        "status": "ok" if loaded else "degraded",
        "version": __version__,
        "model_loaded": loaded,
        "checkpoint": CHECKPOINT,
        "threshold": payload.get("threshold"),
        "thresholds": payload.get("thresholds"),
        "error": STATE["error"],
    }
    return JSONResponse(body, status_code=200 if loaded else 503)


async def _save_upload(upload: UploadFile, dest: Path, chunk: int = 1 << 20) -> None:
    """Stream to disk in 1 MB chunks so the size cap also bounds memory."""
    limit = MAX_UPLOAD_MB * 1024 * 1024
    written = 0
    with dest.open("wb") as fh:
        while data := await upload.read(chunk):
            written += len(data)
            if written > limit:
                raise HTTPException(413, f"{upload.filename} exceeds {MAX_UPLOAD_MB:.0f} MB")
            fh.write(data)
    if written == 0:
        raise HTTPException(422, f"{upload.filename or 'upload'} is empty")


def _video_fps(path: Path) -> float:
    cap = cv2.VideoCapture(str(path))
    try:
        return float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
    finally:
        cap.release()


@app.post("/predict")
async def predict(video: UploadFile = File(...), sensors: UploadFile = File(...)):
    model = STATE["model"]
    if model is None:
        raise HTTPException(503, STATE["error"] or "model checkpoint not loaded")
    dc = STATE["payload"]["data_config"]
    with tempfile.TemporaryDirectory() as td:
        # Never trust client filenames for paths.
        vpath, spath = Path(td) / "clip.mp4", Path(td) / "sensors.csv"
        await _save_upload(video, vpath)
        await _save_upload(sensors, spath)
        try:
            frames = extract_frames(vpath, max_frames=dc["sequence_length"], size=dc["frame_size"])
        except (FileNotFoundError, RuntimeError) as exc:
            raise HTTPException(422, f"could not decode video: {exc}") from exc
        if frames.shape[0] < dc["sequence_length"]:
            pad = np.repeat(frames[-1:], dc["sequence_length"] - frames.shape[0], axis=0)
            frames = np.concatenate([frames, pad], axis=0)
        try:
            aligned = align_sensors_to_frames(spath, n_frames=frames.shape[0], fps=dc["fps"])
        except Exception as exc:
            raise HTTPException(422, f"could not parse sensor csv: {exc}") from exc
        fps = _video_fps(vpath)
    quality = dict(aligned.attrs.get("quality", {}))
    quality["video_fps"] = round(fps, 3)
    quality["video_fps_mismatch"] = bool(fps > 0 and abs(fps - dc["fps"]) > 0.5)
    vid = torch.from_numpy(frames_to_tensor(frames))
    sen = torch.from_numpy(aligned[FEATURE_COLUMNS].to_numpy("float32"))
    payload = STATE["payload"]
    result = predict_sequence(
        model, vid, sen, STATE["device"], payload.get("threshold", 0.5),
        quality=quality, thresholds=payload.get("thresholds"),
    )
    result["data_quality"] = quality
    return result
