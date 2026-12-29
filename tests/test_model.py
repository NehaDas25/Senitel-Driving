import numpy as np
import pytest
import torch

from drive_sentinel.config import cpu_thread_budget
from drive_sentinel.data.preprocess import FEATURE_COLUMNS
from drive_sentinel.evaluate import binary_metrics, select_threshold
from drive_sentinel.models.hybrid import HybridCNNRNN
from drive_sentinel.train import modality_dropout_mask

S = len(FEATURE_COLUMNS)


def test_forward_shapes_and_attention_normalised():
    model = HybridCNNRNN(backbone="resnet18_lite", sensor_dim=S).eval()
    logits, attn = model(torch.rand(2, 8, 3, 64, 64), torch.rand(2, 8, S), return_attention=True)
    assert logits.shape == (2,) and attn.shape == (2, 8)
    assert torch.isfinite(logits).all()
    assert torch.allclose(attn.sum(dim=1), torch.ones(2), atol=1e-5)


def test_resnet50_instantiates():
    model = HybridCNNRNN(backbone="resnet50", visual_embed_dim=128, sensor_dim=S).eval()
    assert model(torch.rand(1, 4, 3, 64, 64), torch.rand(1, 4, S)).shape == (1,)


def test_modality_mask_removes_that_input():
    torch.manual_seed(0)
    model = HybridCNNRNN(sensor_dim=S, visual_embed_dim=32, sensor_embed_dim=16, hidden_dim=32).eval()
    video, sensors = torch.rand(1, 4, 3, 32, 32), torch.rand(1, 4, S)
    cam_only = torch.tensor([[1.0, 0.0]])
    a = model(video, sensors, modality_mask=cam_only)
    b = model(video, sensors * 50, modality_mask=cam_only)
    assert torch.allclose(a, b), "sensors must not influence a camera-only score"
    c = model(video, sensors * 50)
    assert not torch.allclose(a, c)


def test_single_modality_model_ignores_other_input():
    model = HybridCNNRNN(sensor_dim=S, visual_embed_dim=32, hidden_dim=32, modalities=("sensors",)).eval()
    sensors = torch.rand(2, 4, S)
    a = model(torch.zeros(2, 4, 3, 32, 32), sensors)
    b = model(torch.rand(2, 4, 3, 32, 32), sensors)
    assert torch.allclose(a, b)
    with pytest.raises(ValueError):
        HybridCNNRNN(sensor_dim=S, modalities=("lidar",))


def test_sensor_normalisation_is_part_of_state_dict():
    model = HybridCNNRNN(sensor_dim=S)
    model.set_sensor_stats(torch.full((S,), 3.0), torch.full((S,), 2.0))
    state = model.state_dict()
    assert torch.all(state["sensor_mean"] == 3.0) and torch.all(state["sensor_std"] == 2.0)


def test_modality_dropout_never_blanks_both():
    gen = torch.Generator().manual_seed(0)
    mask = modality_dropout_mask(1000, 0.9, ("video", "sensors"), gen)
    assert (mask.sum(dim=1) >= 1).all()
    assert 0.8 < (mask.sum(dim=1) == 1).float().mean() < 1.0
    assert (modality_dropout_mask(10, 0.9, ("sensors",), gen) == 1).all()


def test_threshold_selection_beats_default_on_shifted_scores():
    y = np.array([0, 0, 0, 0, 1, 1, 1, 1])
    p = np.array([0.05, 0.1, 0.15, 0.2, 0.3, 0.35, 0.4, 0.45])  # calibrated low
    t = select_threshold(y, p)
    assert binary_metrics(y, p, t)["f1"] == 1.0
    assert binary_metrics(y, p, 0.5)["f1"] == 0.0


def test_cpu_budget_env_override(monkeypatch):
    monkeypatch.setenv("DRIVESENTINEL_NUM_THREADS", "3")
    assert cpu_thread_budget(8) == 3
    monkeypatch.delenv("DRIVESENTINEL_NUM_THREADS")
    assert cpu_thread_budget(5) == 5
    assert cpu_thread_budget(0) >= 1
