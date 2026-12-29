# DriveSentinel

**Multimodal anomaly detection for autonomous-driving logs: road-camera video fused with vehicle telemetry (CAN / IMU / GPS).**

[![ci](https://github.com/NehaDas25/Senitel-Driving/actions/workflows/ci.yml/badge.svg)](https://github.com/NehaDas25/Senitel-Driving/actions/workflows/ci.yml)
![python](https://img.shields.io/badge/python-3.10%20%7C%203.11%20%7C%203.12-blue)
![pytorch](https://img.shields.io/badge/PyTorch-CPU%20ready-ee4c2c)
![license](https://img.shields.io/badge/license-MIT-green)

## Tools and stack

| Layer | Tools |
|---|---|
| Language | Python 3.10+ |
| Deep learning | **PyTorch** (ResNet encoder, LSTM, additive temporal attention); TensorFlow/Keras reference graph of the production model (`models/tf_keras_reference.py`) |
| Video preprocessing | **OpenCV** (`opencv-python-headless`): mp4 decode, resize, colour conversion |
| Telemetry alignment | **Pandas** + **NumPy**: irregular CAN/IMU log resampled onto the camera clock, data-quality report |
| Metrics and plots | **scikit-learn** (ROC-AUC, PR-AUC), **Matplotlib** |
| Config | YAML (`configs/*.yaml`) via **PyYAML** dataclasses |
| Serving | **FastAPI** + **Uvicorn**, multipart upload (`python-multipart`) |
| Packaging and deploy | **Docker** (multi-stage, non-root, CPU-only torch), **docker compose** (CPU/RAM limits), **Terraform** for Azure Container Apps + ACR (`infra/azure`) |
| CI/CD | **GitHub Actions** (ruff lint, pytest on 3.11/3.12, end-to-end smoke pipeline, Docker build and health check; tagged releases push to GHCR), **Dependabot** |
| Quality | **pytest**, **ruff** |

DriveSentinel scores short windows (8 frames, 0.8 s at 10 FPS) of road-facing video **together with**
frame-aligned vehicle telemetry and flags anomalous events: hard brakes, erratic steering, camera occlusion,
near-collision kinematics, and **sensor disagreement** (wheel speed contradicting the IMU). Every prediction
explains itself: per-modality scores, a physics cross-check, a data-quality report, and the frames the
attention looked at.

> This began as a startup project. Production training used TensorFlow/Keras (ResNet-50 + LSTM + attention)
> on proprietary vehicle logs. Those logs cannot be published, so this repository is a PyTorch reproduction
> with a synthetic generator that reproduces the production **schema and messiness** (irregular sensor rates,
> jitter, dropped cells, dead channels). The numbers below are a pipeline check on synthetic data, not
> on-road performance. See [`MODEL_CARD.md`](MODEL_CARD.md).

---

## Architecture

```mermaid
flowchart LR
    subgraph IN["Raw inputs"]
        V["Camera mp4<br/>10 FPS"]
        S["Telemetry CSV<br/>irregular ~20 Hz,<br/>jitter, NaN, dead channels"]
    end
    subgraph PRE["Preprocessing"]
        F["OpenCV<br/>decode + resize + RGB"]
        A["Pandas alignment<br/>onto camera clock<br/>dedupe, interpolate,<br/>nominal fill, clip"]
        D["Derived features<br/>speed_accel_residual<br/>sensor_missing"]
        Q["Data-quality report"]
    end
    subgraph MODEL["HybridCNNRNN"]
        R["ResNet encoder<br/>per frame"]
        M["Sensor MLP<br/>train-split standardisation"]
        Z["Fuse per timestep<br/>visual + sensor + presence flags"]
        L["LSTM"]
        T["Temporal attention"]
        H["Head: anomaly logit"]
    end
    subgraph OUT["Prediction + diagnostics"]
        P["Fused probability<br/>vs tuned threshold"]
        MS["Camera-only and<br/>telemetry-only scores"]
        X["Cross-modal disagreement<br/>Wheel vs IMU cross-check<br/>Dead-modality auto-mask"]
        NR["needs_review +<br/>review_reasons"]
    end
    V --> F --> R --> Z
    S --> A --> D --> M --> Z
    A --> Q
    Z --> L --> T --> H --> P
    H --> MS --> X
    Q --> X
    P --> NR
    X --> NR
    T -. "attention weights" .-> NR
```

**Why this shape** (details in [`docs/architecture.md`](docs/architecture.md)):

- **Late fusion.** Each modality has its own encoder, so either one can be removed. That makes modality
  dropout, single-modality ablations and per-modality re-scoring possible with one model.
- **LSTM + attention.** Anomalies are events over time, not single frames. Attention pools the window and
  shows the reviewer *which* frame drove the score.
- **Modality dropout (p = 0.2).** One whole modality is blanked per training sample, so the model still
  works when the camera is dead or the CAN bus drops.
- **Threshold tuned on validation**, stored in the checkpoint. A frozen 0.5 is wrong for any real base rate.

| Tensor | Shape (cpu_demo config) |
|---|---|
| video | `(B, 8, 3, 64, 64)` → ResNet-lite → `(B, 8, 128)` |
| sensors | `(B, 8, 11)` = 9 raw channels + 2 derived → MLP → `(B, 8, 64)` |
| fused | `(B, 8, 128 + 64 + 2)` → LSTM(128) → attention → logit `(B,)` |

---

## Failure modes, and what the code does about them

The full catalogue is in [`docs/failure_modes.md`](docs/failure_modes.md). The highlights:

| Failure mode | What DriveSentinel does |
|---|---|
| **Sensor disagreement** (wheel speed vs IMU) | `kinematic_residual` = d(speed)/dt − accel_x (backward difference, 2-frame smoothing). Healthy sensors agree, so a residual > 3 m/s² flags a fault. On 300 realistic logs per class, **0–2% of healthy windows** (hard brakes included) cross the limit and **76% of disagreement faults** do. The learned model handles the rest. A central difference was rejected because it falsely flags healthy emergency stops. |
| **Shortcut leak** (v1.0) | The old generator set `gps_quality = 0.25` exactly on every disagreement sample, so the model could cheat. Removed; GPS dropouts now also occur in normal windows. |
| **Camera vs telemetry disagree** | The model is re-scored camera-only and telemetry-only; opposite verdicts with a gap ≥ 0.5 trigger `needs_review` naming the modality that fires. |
| **Dead camera / dead CAN bus** | `detect_dead_modalities` masks black/flat video or a log with no channels, so serving takes the same path the model was trained on. Robustness is measured in `metrics.json`. |
| **Dead channel** | Nominal fill plus `sensor_missing` flag plus a review reason. The physics check is disabled for imputed speed/IMU, so a dead sensor is never misreported as "disagreement". |
| **Messy logs** | Irregular rates, jitter, duplicates, unsorted rows, NaN, junk strings and impossible values are all handled in `align_sensors_to_frames`, with a `data_quality` report returned to the caller. |
| **Clock offset camera vs CAN** | Not estimated automatically (pass `t0`). Documented as a residual risk. |
| **Synthetic-to-real gap** | The largest risk; metrics here are pipeline checks. |

---

## Quick start (CPU only, no GPU needed)

### Windows (PowerShell)

```powershell
git clone https://github.com/NehaDas25/Senitel-Driving.git
cd Senitel-Driving
python -m venv .venv
.venv\Scripts\activate
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements-dev.txt

# A trained checkpoint ships in the repo. Generate the (deterministic) data and infer right away:
python scripts/prepare_data.py --config configs/cpu_demo.yaml
python scripts/infer.py --ckpt checkpoints/best.pt --index 3

# Or rebuild everything (data -> train -> eval -> infer), about 3 min on a 4-thread budget:
python scripts/run_pipeline.py --config configs/cpu_demo.yaml
```

### Linux / macOS

```bash
git clone https://github.com/NehaDas25/Senitel-Driving.git && cd Senitel-Driving
python -m venv .venv && source .venv/bin/activate
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements-dev.txt
make demo            # = python scripts/run_pipeline.py --config configs/cpu_demo.yaml
make test lint
```

### Individual steps

```bash
python scripts/prepare_data.py --config configs/cpu_demo.yaml              # synthetic data, seconds
python scripts/train.py        --config configs/cpu_demo.yaml              # writes checkpoints/best.pt + reports/
python scripts/evaluate.py     --config configs/cpu_demo.yaml              # metrics, robustness, plots
python scripts/infer.py        --ckpt checkpoints/best.pt --index 3        # JSON diagnostics + review figure
python scripts/ablate.py       --config configs/cpu_demo.yaml --max-cpu-fraction 0.5   # parallel ablation
python -m pytest -q && python -m ruff check .
```

### Serve the API

```bash
uvicorn drive_sentinel.serving.app:app --app-dir src --port 8080       # local
docker compose up --build                                              # container, capped at 2 CPUs / 2 GB
curl http://localhost:8080/health
curl -F video=@data/processed/videos/test/seq_0000.mp4 \
     -F sensors=@data/processed/sensors/test/seq_0000.csv http://localhost:8080/predict
```

`/health` returns 503 until a model is loaded. `/predict` returns the probability, the tuned threshold,
attention weights, per-modality scores, disagreement flags, `needs_review` with plain-language
`review_reasons`, and the `data_quality` report. Bad input returns 422, oversized uploads return 413.

---

## Running on a laptop without exhausting CPU or memory

Built and measured on an 8 GB, 8-thread Windows laptop with no GPU, running alongside a browser.

**Install the CPU-only torch wheel.** It's the single biggest memory saving. Measured peak RSS of
`import torch` alone:

| torch build | Memory per Python process |
|---|---|
| CUDA build (`2.11.0+cu126`), the default `pip install torch` on Windows | 522 MB |
| CPU build (`2.11.0+cpu`), `pip install torch --index-url https://download.pytorch.org/whl/cpu` | 211 MB |

Every ablation worker is a separate process, so on a GPU-less machine the CUDA build wastes about 0.3 GB
*per worker*. The test suite also runs 2.5× faster on the CPU build.

Nothing in the repo grabs every core or all your RAM by default:

| Mechanism | Where |
|---|---|
| Torch threads = half the logical cores; override with `DRIVESENTINEL_NUM_THREADS` or `train.num_threads` | `config.cpu_thread_budget` |
| One inter-op thread, `cv2.setNumThreads(1)` | `config.apply_cpu_budget` |
| Each sequence parsed once and cached **as uint8** (41 MB for all 420 demo windows, vs 165 MB as float32); `num_workers: 0`, so no extra loader processes | `data/dataset.py` |
| **Parallel ablation agents**: fusion, camera-only and telemetry-only models train in separate processes; `workers × threads ≤ cores × max_cpu_fraction`, and workers are also capped by free RAM (at most half of free memory, `--mem-per-worker-gb`); each worker exits after one variant so its memory goes back to the OS | `scripts/ablate.py` |
| Container limited to 2 CPUs and 2 GB, 2 torch threads, 1 uvicorn worker | `docker-compose.yml`, `Dockerfile` |
| Peak memory of every training run is measured and written to `metrics.json` (`peak_memory_mb`) | `config.peak_memory_mb` |

```bash
DRIVESENTINEL_NUM_THREADS=2 python scripts/run_pipeline.py --config configs/cpu_demo.yaml   # gentler run
python scripts/ablate.py --max-cpu-fraction 0.25                                            # 2 cores on an 8-core laptop
python scripts/ablate.py --max-workers 1                                                    # lowest memory: one variant at a time
```

---

## Results (synthetic holdout)

Produced by `python scripts/run_pipeline.py --config configs/cpu_demo.yaml` on a CPU-only, 8 GB Windows laptop
(4 torch threads, CPU torch build): **146 s of training, 928 MB peak memory**,
best epoch 2 of 12 by validation loss. Test split: 100 windows, 44% anomalous.
Full numbers are in [`reports/metrics.json`](reports/metrics.json).

| Operating mode | Threshold (tuned on val) | Accuracy | Precision | Recall | F1 | ROC-AUC |
|---|---|---|---|---|---|---|
| **Fusion (camera + telemetry)** | 0.500 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 |
| Fusion at a fixed 0.5 | 0.500 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 |
| Camera dead (telemetry only) | 0.850 | 0.980 | 1.000 | 0.955 | 0.977 | 0.998 |
| Telemetry dead (camera only) | 0.067 | 0.950 | 1.000 | 0.886 | 0.940 | 0.932 |

Detection rate by anomaly family (and false-alarm rate on normal windows):

| Family | n | Fusion | Camera dead | Telemetry dead |
|---|---|---|---|---|
| `hard_brake` | 10 | 100% | 100% | 100% |
| `near_collision_kinematics` | 9 | 100% | 100% | 100% |
| `erratic_steer` | 8 | 100% | 88% | 100% |
| `visual_occlusion` | 12 | 100% | 92% | 100% |
| `sensor_disagreement` | 5 | 100% | 100% | 0% |
| false alarms on `normal` | 56 | 0% | 0% | 0% |

What the table says:

- **Fusion earns its keep.** With the telemetry dead, the camera alone catches `sensor_disagreement` at 0%
  (a wheel-speed/IMU contradiction is invisible to a camera). With the camera dead, telemetry alone misses some
  steering and occlusion events. Only the fused model covers every family.
- **Degraded operation needs its own threshold.** A single-modality score is distributed differently from the
  fused one. Camera dead (telemetry only): accuracy 0.61 with 39 false alarms at the fused threshold, vs 0.98 with 0 at its own; telemetry dead (camera only): accuracy 0.86 with 0 false alarms at the fused threshold, vs 0.95 with 0 at its own. The worst case here is *camera dead*. That is why the
  checkpoint stores per-mode thresholds and serving switches to them when a dead modality is auto-masked.
- **These are synthetic numbers.** The generator's anomalies are deliberately learnable, so a perfect fusion
  score shows that the pipeline works, not that the detector is road-ready. The production model (TF/Keras
  ResNet-50 on proprietary logs) reached 0.92 accuracy / 0.90 F1 on a real held-out split; see the model card.
- Scoring latency on CPU (2 threads, measured): 12 ms median (13 ms p95) per window, or
  36 ms with full diagnostics (3 forward passes).

### Modality ablation (separately trained models)

`python scripts/ablate.py --config configs/cpu_demo.yaml --max-cpu-fraction 0.5` trains three models in separate
worker processes. With about 2 GB of RAM free it planned
**1 worker × 4 threads** and ran the variants one after another
(409 s in total) instead of risking the laptop's memory.

| Model | Test F1 | Recall | ROC-AUC | `hard_brake` | `near_collision_kinematics` | `erratic_steer` | `visual_occlusion` | `sensor_disagreement` | False alarms | Peak MB |
|---|---|---|---|---|---|---|---|---|---|---|
| fusion | 1.000 | 1.000 | 1.000 | 100% | 100% | 100% | 100% | 100% | 0% | 923 |
| camera_only | 0.914 | 0.841 | 0.938 | 100% | 78% | 100% | 100% | 0% | 0% | 898 |
| telemetry_only | 0.989 | 0.977 | 0.979 | 100% | 100% | 100% | 92% | 100% | 0% | 554 |

![ablation](reports/ablation.png)

![evaluation curves](reports/evaluation_curves.png)
![robustness](reports/robustness.png)
![review figure: a detected sensor-disagreement window](reports/attention_preview.png)

---

## CI/CD

```mermaid
flowchart LR
    PR["push to main / PR"] --> L["lint<br/>ruff"]
    PR --> T["test<br/>pytest, py3.11 + py3.12"]
    T --> S["smoke pipeline<br/>configs/ci.yaml:<br/>data, train, eval, infer"]
    PR --> D["docker<br/>build + /health<br/>model_loaded == true"]
    S --> AR["artifact:<br/>smoke-reports"]
    TAG["tag v*"] --> RB["build + smoke-test image"]
    RB --> GH["push ghcr.io/nehadas25/drive-sentinel"]
    RB --> REL["GitHub Release<br/>best.pt + metrics.json"]
```

- `.github/workflows/ci.yml` runs on every push to `main`, on every PR, and manually. It uses least-privilege
  permissions and cancels superseded runs.
- `.github/workflows/release.yml` runs only on `v*` tags: `git tag v1.1.0 && git push origin v1.1.0`.
- Dependabot keeps pip, Actions and Docker base images current (weekly).

---

## Repository layout

```
├── configs/            cpu_demo.yaml (laptop, produced the shipped checkpoint) · default.yaml · ci.yaml
├── src/drive_sentinel/
│   ├── data/           generate_synthetic.py · preprocess.py (OpenCV + Pandas alignment) · dataset.py
│   ├── models/         resnet.py · attention.py · hybrid.py · tf_keras_reference.py
│   ├── train.py        seeding, CPU budget, modality dropout, val-loss selection, threshold tuning
│   ├── evaluate.py     metrics, per-anomaly-type recall, robustness, plots
│   ├── infer.py        prediction + failure-mode diagnostics
│   ├── visualize.py    review figure (frames, attention, telemetry)
│   └── serving/app.py  FastAPI
├── scripts/            prepare_data · train · evaluate · infer · run_pipeline · ablate
├── tests/              alignment failure modes, model masking, end-to-end train/infer/API
├── checkpoints/best.pt trained on configs/cpu_demo.yaml
├── reports/            metrics.json · ablation.json · *.png (curves, robustness, ablation, review figure)
├── docs/               architecture · failure_modes · data_schema · github · interview
├── infra/azure/        Terraform: ACR + Container Apps + Log Analytics + Storage
└── Dockerfile · docker-compose.yml · Makefile · .github/workflows/
```

## Roadmap

- [ ] nuScenes / BDD100K manifest adapters, plus camera/CAN clock-offset estimation
- [ ] Probability calibration (isotonic) and cost-sensitive threshold search
- [ ] Multi-class head over the anomaly taxonomy
- [ ] Frozen-camera detection (repeated frames) and train-time mp4 decoding to remove train/serve skew
- [ ] ONNX export for edge inference

## License

MIT. See [`LICENSE`](LICENSE).
