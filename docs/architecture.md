# Architecture

DriveSentinel is a late-fusion multimodal anomaly detector for driving logs.
Camera frames carry appearance (occlusion, lane wobble, a red lead-car cue).
Telemetry carries kinematics the camera cannot see (wheel speed vs IMU,
brake/throttle, yaw). A residual CNN encodes each frame, an MLP encodes each
telemetry row, an LSTM runs over the fused sequence, and additive temporal
attention pools it into one anomaly logit per window.

The production system used a TF/Keras ResNet-50 on proprietary logs
(`src/drive_sentinel/models/tf_keras_reference.py` keeps a reference of that
graph). This repository is a PyTorch reproduction trained on a synthetic
generator with the same schema; see [`failure_modes.md`](failure_modes.md) for
what that does and does not prove, and [`data_schema.md`](data_schema.md) for
the input contract.

## 1. End-to-end system

```mermaid
flowchart LR
    subgraph inputs["Raw inputs"]
        MP4["Camera mp4<br/>10 FPS"]
        CSV["Telemetry CSV<br/>irregular ~20 Hz, jitter, NaN cells"]
    end

    subgraph prep["Preprocessing (data/preprocess.py)"]
        DEC["extract_frames<br/>OpenCV decode + INTER_AREA resize"]
        TEN["frames_to_tensor<br/>BGR uint8 to RGB float in 0..1"]
        ALN["align_sensors_to_frames<br/>Pandas: coerce, dedupe, sort,<br/>interpolate onto 10 FPS camera clock,<br/>nominal fill, clip to physical range"]
        DER["Derived features<br/>speed_accel_residual<br/>sensor_missing"]
        QR["Data-quality report<br/>df.attrs quality"]
    end

    DEAD["detect_dead_modalities<br/>black/flat camera or no telemetry<br/>sets modality mask to 0"]
    MODEL["HybridCNNRNN<br/>(models/hybrid.py)"]

    subgraph out["Outputs (infer.predict_sequence)"]
        P["anomaly_probability<br/>(fused)"]
        TH["threshold<br/>(tuned on val, from checkpoint)"]
        AW["attention_weights<br/>peak_attention_frame"]
        MS["modality_scores<br/>camera_only / telemetry_only"]
        DIS["modality_disagreement<br/>sensor_consistency"]
        NR["needs_review<br/>review_reasons"]
    end

    subgraph consumers["Consumers"]
        CLI["CLI: scripts/infer.py, evaluate.py<br/>review figure + report plots"]
        API["FastAPI POST /predict<br/>in Docker (adds data_quality)"]
    end

    MP4 --> DEC --> TEN --> MODEL
    CSV --> ALN --> DER --> MODEL
    ALN --> QR
    TEN --> DEAD
    QR --> DEAD
    DEAD --> MODEL
    QR --> NR
    MODEL --> P & AW & MS
    P --> TH
    MS --> DIS
    TH --> NR
    DIS --> NR
    P & AW & NR --> CLI
    P & AW & NR --> API
    QR --> CLI
    QR --> API
```

Notes on the flow as implemented:

- Training reads cached `.npy` frame stacks (`frame_path`) when present and
  only falls back to decoding `video_path` with OpenCV. The API always decodes
  an uploaded mp4. See the train/serve skew entry in `failure_modes.md`.
- `align_sensors_to_frames` builds the frame grid as
  `start + arange(n_frames) / fps`, where `start` is the first sensor
  timestamp unless `t0` is passed. The CLI, dataset and API never pass `t0`.
- The model input is 11 channels: the 9 raw telemetry columns plus
  `speed_accel_residual` and `sensor_missing` (`FEATURE_COLUMNS` in
  `preprocess.py`). `data.sensor_dim: 9` in the YAML configs describes the raw
  channels only; the model width comes from `len(FEATURE_COLUMNS)` in
  `train.model_kwargs`.

## 2. Model and tensor shapes

Default dimensions from `configs/cpu_demo.yaml`: `T = 8`, `H = W = 64`,
`backbone = resnet18_lite`, `Dv = visual_embed_dim = 128`,
`Ds = sensor_embed_dim = 64`, `hidden_dim = 128`, `lstm_layers = 1`,
unidirectional, `attention_heads = 1`, `dropout = 0.25`,
`modality_dropout = 0.2`.

```mermaid
flowchart TB
    V["video (B, T, 3, H, W)<br/>B x 8 x 3 x 64 x 64"]
    S["sensors (B, T, 11)<br/>9 raw + 2 derived"]
    M["modality_mask (B, 2)<br/>video, sensors in 0/1"]

    V --> R["reshape to (B*T, 3, H, W)"]
    R --> ENC["ResNetEncoder per frame<br/>resnet18_lite: 3 BasicBlock stages 32/64/128<br/>avg-pool, Linear to Dv, ReLU"]
    ENC --> VE["visual (B, T, Dv)<br/>Dv = 128"]

    S --> NORM["standardise with buffers<br/>sensor_mean, sensor_std<br/>(fitted on train split, std clamped at 1e-3)"]
    NORM --> MLP["sensor MLP<br/>Linear 11 to 64, ReLU, Dropout,<br/>Linear 64 to 64, ReLU"]
    MLP --> SE["sensor (B, T, Ds)<br/>Ds = 64"]

    M --> MM["mask = allowed x modality_mask"]
    VE --> MUL1["visual x mask_video"]
    SE --> MUL2["sensor x mask_sensors"]
    MM --> MUL1
    MM --> MUL2
    MM --> FL["presence flags (B, T, 2)"]

    MUL1 --> CAT["concat (B, T, Dv + Ds + 2)<br/>(B, 8, 194)"]
    MUL2 --> CAT
    FL --> CAT
    CAT --> LSTM["LSTM, 1 layer, hidden 128<br/>(B, T, 128)"]
    LSTM --> ATT["TemporalAttention (additive)<br/>score = w . tanh(W h_t)<br/>softmax over T"]
    ATT --> CTX["context (B, 128)"]
    ATT --> AWT["attention weights (B, T)"]
    CTX --> HEAD["head: Dropout, Linear 128 to 64, ReLU, Linear 64 to 1"]
    HEAD --> LOGIT["logit (B,)"]
```

Details that matter when reading the code:

- `allowed` is a persistent buffer of which modalities the model was built
  with (`modalities` in the config). A single-modality ablation model skips the
  CNN entirely when video is not allowed and feeds zeros instead.
- A masked modality has its embedding multiplied by 0 and its presence flag
  set to 0, so "absent" is distinguishable from "present and normal".
- With `attention_heads > 1`, per-head softmax weights are averaged into a
  single `(B, T)` weight vector.
- `backbone: resnet50` swaps in a 3-4-6-3 bottleneck stack (2048-d pooled
  features projected to `Dv`). No ImageNet weights are loaded in either case.

## 3. Training and evaluation flow

```mermaid
flowchart TB
    A["apply_cpu_budget(num_threads)<br/>seed_everything(seed)"] --> B["make_loader for train / val / test<br/>(in-memory item cache, num_workers 0)"]
    B --> C["sensor_stats(train_loader)<br/>per-channel mean/std over all train frames"]
    C --> D["model.set_sensor_stats"]
    D --> E["for each epoch"]
    E --> F["modality_dropout_mask:<br/>with prob p blank exactly one modality<br/>(never both)"]
    F --> G["BCEWithLogits, pos_weight 1.4<br/>AdamW, grad clip 1.0, cosine LR"]
    G --> H["val loss (no masking)<br/>+ val F1/AUROC at 0.5 for logging"]
    H --> I{"val loss improved?"}
    I -- yes --> J["save .best_epoch.tmp.pt<br/>(model_state, epoch)"]
    I -- no --> E
    J --> E
    E -- done --> K["reload best weights"]
    K --> L["calibrate_thresholds on val<br/>fusion, camera_only, telemetry_only<br/>F1-optimal midpoint; ties go lower"]
    L --> M["full_report on test"]
    M --> M1["at_0.5 and at_tuned_threshold metrics"]
    M --> M2["per_anomaly_type flag rate<br/>(normal reported as false_alarm_rate)"]
    M --> M3["robustness: camera_failed mask (0,1)<br/>sensors_failed mask (1,0)<br/>each at its own mode threshold"]
    M1 & M2 & M3 --> N["reports/metrics.json<br/>evaluation_curves.png, metric_bars.png,<br/>robustness.png"]
    L --> O["checkpoint v2: write best.pt once,<br/>delete the tmp snapshot"]
```

The v2 checkpoint written at the end of `train.train` contains exactly these
keys:

| Key | Content |
|---|---|
| `format_version` | `2` |
| `drive_sentinel_version` | package `__version__` (`1.1.0`) |
| `model_state` | `state_dict`, including the `sensor_mean`, `sensor_std` and `allowed` buffers |
| `config` | `model_kwargs(cfg)`: backbone, dims, `sensor_dim = 11`, dropout, LSTM settings, heads, `modalities` |
| `data_config` | `sequence_length`, `frame_size`, `fps`, `feature_columns` |
| `threshold` | fused-mode threshold tuned on val |
| `thresholds` | per-mode thresholds: `fusion`, `camera_only`, `telemetry_only` |
| `val_metrics` | `binary_metrics` on val at the tuned threshold |
| `best_epoch` | epoch with the lowest val loss |

`load_model` rejects any file whose `format_version` is missing or below 2
with a "retrain" error. During training only a weights-only snapshot
(`checkpoints/.best_epoch.tmp.pt`) is written; `best.pt` is written once, as a
complete v2 checkpoint, after threshold calibration.

`metrics.json` holds the config, device, thread count, train time,
`best_epoch`, `threshold`, val metrics, per-epoch `history`, and the test
report without raw arrays. Final numbers: see `reports/metrics.json`.

## 4. CPU budgeting

The project is sized for a CPU-only laptop that is also used for other work.

```mermaid
flowchart LR
    subgraph single["Single process: config.cpu_thread_budget"]
        E1{"env DRIVESENTINEL_NUM_THREADS<br/>set and > 0?"}
        E1 -- yes --> T1["use env value"]
        E1 -- no --> E2{"config train.num_threads > 0?"}
        E2 -- yes --> T2["use config value"]
        E2 -- no --> T3["max(1, cpu_count // 2)"]
        T1 & T2 & T3 --> AP["apply_cpu_budget:<br/>torch.set_num_threads(n)<br/>set_num_interop_threads(1)<br/>cv2.setNumThreads(1)"]
    end

    subgraph abl["Ablation: scripts/ablate.py plan_budget"]
        B1["budget = max(1, int(cores x max_cpu_fraction))<br/>default fraction 0.5"]
        B1 --> B2["workers = max(1, min(n_jobs, budget))"]
        B2 --> B3["threads = max(1, budget // workers)"]
        B3 --> B4["ProcessPoolExecutor<br/>spawn context"]
        B4 --> B5["each worker sets<br/>DRIVESENTINEL_NUM_THREADS and<br/>OMP_NUM_THREADS before importing torch"]
    end
```

Because `workers <= budget` and `threads = budget // workers`,
`workers x threads <= budget` always holds. When the budget is smaller than
the number of variants (for example 2 cores at 0.5 gives a budget of 1), the
variants queue on fewer workers instead of oversubscribing. The ablation trains `fusion`, `camera_only` and
`telemetry_only` variants and writes `reports/ablation.json` and
`reports/ablation.png` (flag rate per anomaly family per variant).

Other CPU controls: `num_workers: 0` in all configs (the dataset caches each
parsed item in memory, so repeated CSV parsing is avoided without worker
processes); the Dockerfile sets `OMP_NUM_THREADS`, `MKL_NUM_THREADS` and
`DRIVESENTINEL_NUM_THREADS` to 2 and runs one uvicorn worker;
`docker-compose.yml` limits the API to `cpus: "2"` and `mem_limit: 2g`.

## 5. CI/CD

```mermaid
flowchart LR
    subgraph ci["ci.yml: push to main, pull_request, manual"]
        L["lint<br/>ruff check, py3.11"]
        T["test matrix<br/>pytest on py3.11 and py3.12<br/>CPU torch wheel"]
        SP["smoke-pipeline<br/>run_pipeline.py --config configs/ci.yaml<br/>assert metrics.json parses,<br/>upload reports"]
        D["docker<br/>build image, run with --cpus 2,<br/>poll /health until model_loaded is true"]
        T --> SP
    end

    subgraph rel["release.yml: push tag v*"]
        R1["build image + smoke-test /health"]
        R2["push to GHCR<br/>tags: version, major.minor, latest"]
        R3["GitHub Release<br/>attach checkpoints/best.pt<br/>and reports/metrics.json"]
        R1 --> R2 --> R3
    end
```

CI pins `DRIVESENTINEL_NUM_THREADS=2` and `OMP_NUM_THREADS=2` for all jobs.
`lint`, `test` and `docker` run in parallel; only `smoke-pipeline` depends on
`test`. The release image bakes in the committed `checkpoints/best.pt`, so the
tag must be cut after that file has been regenerated as a v2 checkpoint, or the
health check fails on `model_loaded`.

## 6. Design choices

| Choice | Reason |
|---|---|
| Late fusion (separate encoders, concat per timestep) | Each modality keeps its own encoder, so either can be masked out. That makes modality dropout, single-modality ablations and per-modality re-scoring possible with one model. Early pixel/sensor fusion would not allow that. |
| LSTM + temporal attention | Anomalies are events with an onset inside the window (brake ramp, occlusion burst, steering spike), not properties of one frame. The LSTM models the order; attention pools it and returns per-frame weights a reviewer can check against the clip. |
| Modality dropout (`modality_dropout`, one modality per sample, never both) | Teaches the model to produce a sensible score when the camera or the telemetry is absent, which is what makes `camera_failed` / `sensors_failed` robustness and the `camera_only` / `telemetry_only` scores meaningful. A model never trained with masked inputs would give arbitrary outputs under those masks. |
| Threshold tuned on val and stored in the checkpoint | The fused probability is not calibrated and the class balance differs between splits and deployments, so a fixed 0.5 is arbitrary. F1-optimal with ties to the lower threshold favours recall, since a missed incident is the costly error. |
| Best epoch chosen by val loss, not val F1 | On a small val split F1 saturates (many epochs tie at the maximum) and is a step function of the threshold. Loss is continuous and keeps ranking epochs after F1 stops moving. |
| Standardisation stored as model buffers | Mean/std fitted on train travel inside `state_dict`, so serving cannot apply different scaling than training. |
| Derived `speed_accel_residual` | Gives the model an explicit physics cross-check between wheel speed and IMU instead of hoping it learns differentiation from 8 samples. |

## 7. Latency and compute

The shipped configuration targets a CPU-only laptop: `resnet18_lite`, 64x64
frames, 8-frame windows, batch 16, `device: cpu` in `cpu_demo.yaml`, and half
the logical cores by default. Per-epoch wall time is logged as
`epoch_seconds` in `metrics.json`. The API serves one window per request on
CPU with 2 threads.

`backbone: resnet50` is available for GPU training (`device: auto` in
`default.yaml` selects CUDA when present). It is much heavier per frame and the
encoder runs on `B x T` frames per batch, so it is not practical on the laptop
budget. No latency figures are published for this repository; measure p95 on
the target hardware before relying on any.
