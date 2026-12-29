"""End-to-end smoke test: generate -> train -> infer -> serve, on a tiny split."""

import sys
from pathlib import Path

import pytest

from drive_sentinel.config import AppConfig
from drive_sentinel.data.generate_synthetic import generate_dataset
from drive_sentinel.infer import load_model, predict_from_manifest
from drive_sentinel.train import train

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))


@pytest.fixture(scope="module")
def trained(tmp_path_factory):
    root = tmp_path_factory.mktemp("ds")
    data = root / "data"
    for i, (split, n) in enumerate([("train", 16), ("val", 8), ("test", 8)]):
        generate_dataset(data, n, seq_len=4, frame_size=16, anomaly_rate=0.5, seed=i, split=split, sample_videos=1)
    cfg = AppConfig()
    cfg.data.sequence_length, cfg.data.frame_size = 4, 16
    cfg.model.visual_embed_dim, cfg.model.sensor_embed_dim, cfg.model.hidden_dim = 16, 8, 16
    cfg.train.epochs, cfg.train.batch_size, cfg.train.num_threads, cfg.train.device = 1, 8, 1, "cpu"
    cfg.train.checkpoint_dir = str(root / "ckpt")
    cfg.train.reports_dir = str(root / "reports")
    summary = train(cfg, data_root=data, verbose=False)
    return root, data, summary


def test_training_writes_checkpoint_and_reports(trained):
    root, _, summary = trained
    assert (root / "ckpt" / "best.pt").exists()
    assert (root / "reports" / "metrics.json").exists()
    assert (root / "reports" / "robustness.png").exists()
    assert 0.0 <= summary["threshold"] <= 1.0
    assert {"camera_failed", "sensors_failed"} <= set(summary["test"]["robustness"])


def test_inference_reports_failure_mode_diagnostics(trained):
    root, data, _ = trained
    model, payload = load_model(root / "ckpt" / "best.pt")
    assert payload["data_config"]["sequence_length"] == 4
    result, _ = predict_from_manifest(
        root / "ckpt" / "best.pt", data / "manifest_test.csv", 0, model_and_payload=(model, payload)
    )
    for key in ("anomaly_probability", "modality_scores", "modality_disagreement", "sensor_consistency"):
        assert key in result
    assert len(result["attention_weights"]) == 4


def test_api_health_and_predict(trained, monkeypatch):
    from fastapi.testclient import TestClient

    from drive_sentinel.serving import app as app_mod

    root, data, _ = trained
    monkeypatch.setattr(app_mod, "CHECKPOINT", str(root / "ckpt" / "best.pt"))
    with TestClient(app_mod.app) as client:
        app_mod.load_state(str(root / "ckpt" / "best.pt"))
        assert client.get("/health").json()["model_loaded"] is True
        video = next((data / "videos" / "test").glob("*.mp4"))
        sensors = data / "sensors" / "test" / f"{video.stem}.csv"
        files = {
            "video": ("../../evil.mp4", video.read_bytes(), "video/mp4"),
            "sensors": ("s.csv", sensors.read_bytes(), "text/csv"),
        }
        r = client.post("/predict", files=files)
        assert r.status_code == 200, r.text
        body = r.json()
        assert 0.0 <= body["anomaly_probability"] <= 1.0
        assert "data_quality" in body

        bad = {"video": ("x.mp4", b"not a video", "video/mp4"), "sensors": files["sensors"]}
        assert client.post("/predict", files=bad).status_code == 422


def test_dead_camera_is_masked_and_flagged(trained):
    import torch

    from drive_sentinel.infer import predict_sequence

    root, data, _ = trained
    model, payload = load_model(root / "ckpt" / "best.pt")
    _, item = predict_from_manifest(
        root / "ckpt" / "best.pt", data / "manifest_test.csv", 0, model_and_payload=(model, payload)
    )
    r = predict_sequence(model, torch.zeros_like(item["video"]), item["sensors"], torch.device("cpu"))
    assert r["dead_modalities"]["camera_dead"] is True
    assert r["modalities_used"] == ["sensors"]
    assert r["needs_review"] and any("camera" in x for x in r["review_reasons"])


def test_health_is_503_without_model(monkeypatch, tmp_path):
    from fastapi.testclient import TestClient

    from drive_sentinel.serving import app as app_mod

    monkeypatch.setattr(app_mod, "CHECKPOINT", str(tmp_path / "missing.pt"))
    with TestClient(app_mod.app) as client:
        app_mod.load_state(str(tmp_path / "missing.pt"))
        r = client.get("/health")
        assert r.status_code == 503 and r.json()["model_loaded"] is False
        assert client.post("/predict", files={"video": ("a", b"x"), "sensors": ("b", b"y")}).status_code == 503


def test_ablation_budget_never_oversubscribes():
    from ablate import plan_budget

    for cores in (1, 2, 4, 8, 16):
        for frac in (0.25, 0.5, 1.0):
            w, t = plan_budget(3, frac, cores)
            assert w * t <= max(1, int(cores * frac))
            assert w >= 1 and t >= 1
    # RAM is the binding limit on a small laptop: 2.2 GB free -> one worker, all budgeted threads.
    assert plan_budget(3, 0.5, 8, free_gb=2.2, mem_per_worker_gb=1.5) == (1, 4)
    assert plan_budget(3, 0.5, 8, free_gb=16.0, mem_per_worker_gb=1.5) == (3, 1)
