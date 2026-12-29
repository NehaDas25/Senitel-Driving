# Model card: DriveSentinel hybrid CNN-RNN (v1.1.0)

## Intended use

Offline and near-real-time flagging of anomalous windows in multimodal driving logs (road camera + vehicle
telemetry), so that AV perception and data-platform engineers can triage incidents. Every flag carries
`review_reasons` for a human. This is **not** a safety controller.

## Out of scope

- Closed-loop vehicle control or any safety-rated function
- Legal determination of fault
- Pedestrian intent prediction
- Night, weather, sensor suites or camera placements not represented in training

## Architecture

Late-fusion hybrid CNN-RNN with temporal attention (`src/drive_sentinel/models/hybrid.py`).

| Component | Demo configuration (`configs/cpu_demo.yaml`) | Production analogue |
|---|---|---|
| Spatial encoder | `resnet18_lite` (3 residual stages, 64×64 input) → 128-d per frame | ResNet-50 (`backbone: resnet50`) |
| Telemetry encoder | standardisation (train-split stats in the checkpoint) → 2-layer MLP → 64-d | same |
| Inputs per frame | 9 raw channels + `speed_accel_residual` + `sensor_missing` = 11 | 9 raw channels |
| Temporal | 1-layer LSTM (128) over [visual, sensor, 2 presence flags] | same |
| Pooling | additive temporal attention (weights returned for review) | same |
| Head | MLP → 1 anomaly logit | same |
| Robustness | modality dropout p = 0.2 (one modality blanked per sample) | none |

Framework note: the production trainer used TensorFlow/Keras (`models/tf_keras_reference.py` keeps the
reference graph). This repository is a PyTorch reproduction, so the project runs on a CPU laptop without a
TensorFlow install.

## Training data

| Split | Source | Published here? |
|---|---|---|
| Production train/val/test | Proprietary vehicle telemetry + road video | No |
| Public demo | Synthetic generator `data/generate_synthetic.py`: 240 / 80 / 100 windows, about 40% anomalous, 5 anomaly families | Regenerated deterministically (`seed: 42`) |

The synthetic generator is kinematically consistent: wheel speed integrates the true acceleration, and the IMU
measures it with noise. Telemetry is logged at an irregular ~20 Hz with jitter, 3% dropped cells, and a whole
channel offline in 6% of windows. Normal windows include benign nuisances (GPS tunnel dropouts). Event onset
and duration are random.

## Decision policy

- The fused threshold, plus separate thresholds for degraded camera-only and telemetry-only operation, are
  tuned on validation (F1-optimal midpoint, ties go to the lower threshold) and stored in the checkpoint.
- When a camera is black/flat or the log has no channels, that modality is masked and the degraded-mode
  threshold is used.
- `needs_review` is raised for: cross-modal disagreement, wheel-speed/IMU contradiction (residual > 3 m/s²),
  offline channels, a log that doesn't cover the window, clipped impossible values, a video fps mismatch, or
  a score within 0.1 of the threshold.

## Production evaluation (proprietary holdout)

These figures come from the original TF/Keras training run on internal logs. They are **not** reproduced by
this repository.

| Metric | Value |
|---|---|
| Accuracy | 0.92 |
| F1 | 0.90 |
| Notes | ROC-AUC curves used for threshold selection |

## Demo evaluation (synthetic holdout)

Test split of 100 windows (44% anomalous), checkpoint `checkpoints/best.pt`, written to
`reports/metrics.json`:

| Mode | Threshold | Accuracy | Precision | Recall | F1 | ROC-AUC |
|---|---|---|---|---|---|---|
| Fusion | 0.500 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 |
| Camera dead (telemetry only) | 0.850 | 0.980 | 1.000 | 0.955 | 0.977 | 0.998 |
| Telemetry dead (camera only) | 0.067 | 0.950 | 1.000 | 0.886 | 0.940 | 0.932 |

Fusion false-alarm rate on normal windows: 0%. Sensor-disagreement detection:
100% fused, 0% camera-only.
Per-family rates and the modality ablation are in the README.

Treat these as a **pipeline check**. The synthetic anomalies are deliberately learnable, so near-perfect
scores mean the plumbing works, not that the detector is road-ready.

## Known limitations

See [`docs/failure_modes.md`](docs/failure_modes.md). The most important:

1. **Synthetic-to-real gap.** No real optics, traffic, weather or night; perfect labels; one event per window.
2. **Camera/CAN clock offset is not estimated.** Pass `t0` after estimating it upstream.
3. **Single-modality operation is weaker** (see the robustness table), especially camera-only.
4. **Frozen (non-black) camera frames** are not detected as a dead modality.
5. **Thresholds need recalibration** for every deployment's base rate.

## Ethical and safety notes

- False negatives (missed incidents) cost more than false positives here, so threshold ties go to recall.
  Deployments should use a cost matrix.
- Camera-only failures (glare, occlusion) must not be the sole signal, which is why telemetry is fused and
  dead modalities are masked.
- Do not deploy this checkpoint as a safety-rated component.
- Real driving data contains faces, licence plates and location traces. Never commit it (`data/raw/` is
  gitignored).

## Compute

- Demo training: CPU only (CPU torch build), 4 torch threads on an 8-thread laptop, 12 epochs,
  146 s, 928 MB peak memory.
- Model size: 0.91 M parameters (3.7 MB checkpoint).
- Inference (2 threads, measured): 12 ms median / 13 ms p95 per window; 36 ms median with
  full diagnostics.
- Docker serving is capped at 2 CPUs / 2 GB (`docker-compose.yml`).
- Production analogue: GPU inference in Docker on Azure Container Apps (`infra/azure`).
