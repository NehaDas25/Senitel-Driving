# Failure modes

This is a catalogue of the ways DriveSentinel can be wrong, written for an
engineer who has to decide whether to trust a score on a real log. Each entry
states the symptom in the logs, why it matters, what the code does about it,
and what it does not handle.

Function names refer to:

- `src/drive_sentinel/data/preprocess.py`: `align_sensors_to_frames`,
  `kinematic_residual`, `extract_frames`
- `src/drive_sentinel/infer.py`: `predict_sequence`, `sensor_consistency`,
  `load_model`, constants `DISAGREEMENT_MARGIN = 0.5`,
  `KINEMATIC_RESIDUAL_LIMIT = 3.0`
- `src/drive_sentinel/train.py`: `modality_dropout_mask`, `sensor_stats`
- `src/drive_sentinel/evaluate.py`: `select_threshold`, `full_report`
- `src/drive_sentinel/serving/app.py`: `load_state`, `/health`, `/predict`

Every number in this document comes from the synthetic generator. Real-log
performance is unknown until the model is evaluated on real logs (see
[Synthetic-to-real gap](#9-synthetic-to-real-gap)).

## Summary

| # | Failure mode | Handled by | Main residual risk |
|---|---|---|---|
| 1 | Wheel speed vs IMU disagreement | `kinematic_residual`, `sensor_consistency`, learned model | Weak IMU faults below 3.0 m/s^2; road grade and real wheel slip |
| 2 | Camera and telemetry tell different stories | `predict_sequence` per-modality re-scoring | Only works for a two-modality model; per-modality scores are not separately calibrated |
| 3 | Dead or occluded camera | modality dropout, presence flags, `detect_dead_modalities` auto-mask | Frozen (repeated) frames and partial occlusion are not detected as dead |
| 4 | Dropped CAN bus or missing channel | nominal fill, `sensor_missing`, residual gating, channel dropout in training, auto-mask | Only one dead channel per window is simulated in training |
| 5 | Messy telemetry (rates, jitter, duplicates, NaN, junk, impossible values, short log) | `align_sensors_to_frames` + `data_quality` feeding `review_reasons` | Clipping is applied after interpolation |
| 6 | Clock offset camera vs CAN | not corrected | Silent misalignment |
| 7 | Threshold miscalibration, imbalance, shift | `select_threshold`, threshold in checkpoint | Needs recalibration per deployment |
| 8 | Small validation set saturating | val-loss selection, larger val split | Threshold still tuned on a small split |
| 9 | Synthetic-to-real gap | none (by construction) | The largest risk |
| 10 | Serving failures | fixed temp names, streamed size cap, 422/413/503 paths, `/health` 503 without a model, fps check | No auth or rate limiting |
| 11 | Laptop CPU or memory exhaustion | thread caps, RAM-aware ablation workers, uint8 cache, CPU-only torch, compose limits | Cache grows with dataset size |
| 12 | Train/serve input skew | none | Training frames are raw `.npy`, serving frames are decoded mp4 |

---

## 1. Sensor disagreement (wheel speed vs IMU)

**Symptom in real logs.** Wheel-speed-derived acceleration and the IMU
longitudinal acceleration stop agreeing: wheel speed jumps (slip, a tone-ring
fault, a CAN scaling error) while the IMU shows smooth motion, or the IMU spikes
(loose mount, saturation, bias step) while wheel speed is smooth.

**Why it matters.** Downstream planning and localisation fuse both signals. A
detector that only looks at each channel in isolation will see two plausible
signals and miss the contradiction.

**What DriveSentinel does.**

- `kinematic_residual(speed, accel_x, fps)` computes `d(speed)/dt - accel_x`
  on the aligned 10 FPS grid using a backward difference
  (`(v[t] - v[t-1]) * fps`), then averages each residual with the previous one
  (a 2-frame smoothing kernel `[0.5, 0.5]`). The result is stored as the
  `speed_accel_residual` feature, so the learned model sees it as an input.
- A central difference was tried and rejected. At the abrupt end of a hard
  brake, a central difference mixes the braking interval with the following
  interval, so the estimated `dv/dt` lags the IMU and the residual spikes.
  That raised a false "disagreement" on a healthy emergency stop. The backward
  difference compares `dv/dt` over an interval with the acceleration over that
  same interval.
- `sensor_consistency` takes the maximum absolute residual over the window and
  sets `imu_wheel_speed_disagree` when it exceeds
  `KINEMATIC_RESIDUAL_LIMIT = 3.0` m/s^2. `predict_sequence` adds the review
  reason "wheel speed and IMU acceleration contradict each other", and the
  worst frame index is reported as `worst_frame`.

**Measured on the synthetic generator** (300 irregular, NaN-containing logs
per class, rendered with `render_sensor_log` and aligned with
`align_sensors_to_frames`):

| Windows | p95 of max \|residual\| | Exceed 3.0 m/s^2 |
|---|---|---|
| Sensor-healthy classes: `normal`, `hard_brake`, `near_collision_kinematics`, `erratic_steer`, `visual_occlusion` | about 1.9 to 2.4 m/s^2 | 0 to 2% (highest for abrupt hard brakes) |
| `sensor_disagreement` | median 3.75 m/s^2 | 76% |

The misses are the weaker `imu_spike` variant. The generator draws one of two
modes per window: `wheel_slip` adds `8.0 * phase` m/s to wheel speed (a large
`dv/dt` jump), while `imu_spike` adds `+/-4.0 * phase` m/s^2 to `accel_x`,
which in early frames of the event is below the 3.0 limit. Those windows must
be caught by the learned model, not by the rule.

**Shortcut leak removed in v1.1.** The v1.0 generator set `gps_quality = 0.25`
exactly on every `sensor_disagreement` sample. The model could detect the class
from one constant value without looking at speed or IMU, and the reported
accuracy on that class said nothing about disagreement detection. In v1.1:

- `sensor_disagreement` is produced only by the wheel/IMU offsets above and
  does not touch `gps_quality`;
- GPS dropouts are a nuisance on any window, including normal ones: with
  probability 0.2 a "tunnel" lowers `gps_quality` to about `N(0.3, 0.08)` for 3
  consecutive frames.

**Residual risk.**

- IMU faults whose effect stays below 3.0 m/s^2 are not caught by the rule.
- Real `accel_x` includes a gravity component on slopes (road grade) and pitch
  under braking, and IMUs have mounting bias. None of that exists in the
  generator, so the 3.0 m/s^2 limit and the 0% healthy exceedance rate have not
  been validated on real data.
- Real wheel slip under ABS braking is a physical disagreement, not a sensor
  fault. The rule cannot distinguish them.
- The rule uses the maximum over the window, so one bad interpolated sample can
  trigger it.
- The 2-frame smoothing that protects healthy hard brakes also averages away a
  fault whose sign flips frame to frame (an oscillating or noisy IMU). Found
  the hard way: an early v1.1 generator redrew the IMU-spike sign on every
  frame, and the rule missed those windows. The generator now keeps one sign
  per event, like a real bias or mount fault; oscillating faults are left to
  the learned model.

## 2. Cross-modal disagreement (camera vs telemetry)

**Symptom.** The camera shows something the telemetry does not (an occluded
lens, glare, an object on the road with no driver reaction), or the telemetry
shows something the camera does not (a sensor fault, a frozen CAN value, a
kinematic event with nothing visible).

**Why it matters.** A single fused probability hides which input drove it. A
high fused score caused only by a dirty lens is a different ticket from one
caused by a hard brake.

**What DriveSentinel does.**

- Training applies `modality_dropout_mask`: for a random `modality_dropout`
  fraction of samples (0.2 in `cpu_demo.yaml`) exactly one modality is blanked,
  never both. The model therefore produces meaningful scores with either input
  removed.
- `predict_sequence` re-scores the same window with mask `(1, 0)`
  (`camera_only`) and `(0, 1)` (`telemetry_only`) and returns both in
  `modality_scores`, plus `modality_gap = |camera_only - telemetry_only|`.
- `modality_disagreement` is True when the two verdicts fall on opposite sides
  of the threshold **and** the gap is at least `DISAGREEMENT_MARGIN = 0.5`.
  This adds the review reason "cross-modal disagreement: only the camera sees
  an anomaly" (or "only the telemetry") and sets `needs_review`.

**Residual risk.**

- Per-modality scores exist only for a model built with both modalities. For
  ablation models `modality_scores` is empty and disagreement is always False.
- The single-modality scores come from the same network with an input masked;
  they are not independent detectors. Their score distributions differ from
  the fused score, so each mode gets its own threshold, tuned on val by
  `calibrate_thresholds` and stored in the checkpoint as `thresholds`
  (`fusion`, `camera_only`, `telemetry_only`). Each per-modality verdict is
  compared against its own threshold. In v1.1 development, reusing the fused
  threshold for the camera-only path flagged every normal window.
- `camera_clarity` is a telemetry column. The `telemetry_only` score can
  therefore see a visual occlusion through that channel, which reduces the
  disagreement signal for that family. See `data_schema.md`.

## 3. Dead or occluded camera

**Symptom.** Black, frozen, saturated or noisy frames; a lens covered by dirt,
rain or glare.

**Why it matters.** The visual encoder will produce some embedding for any
input. A black frame is not "no information" to the model unless it is told so.

**What DriveSentinel does.**

- Modality dropout trains the model to work from telemetry alone with the video
  embedding zeroed and the video presence flag set to 0.
- `full_report` measures this as `robustness.camera_failed` in
  `reports/metrics.json` (video masked, sensors kept), with overall metrics and
  per-anomaly-type flag rates. Values: see `reports/metrics.json`.
- In the synthetic data, `visual_occlusion` darkens and adds noise to frames
  and drops `camera_clarity` to about 0.15, so occlusion is a labelled anomaly
  class.

- `predict_sequence` calls `detect_dead_modalities`: when at least 75% of
  frames are black (mean < 0.03) or flat (std < 0.01), the camera is treated
  as dead, its mask is set to 0, and the window is scored on telemetry only.
  `modalities_used` in the result records this, and the review reason
  "camera feed is black/flat; scored on telemetry only" is added. This is the
  same masked path that `robustness.camera_failed` measures.

**Residual risk.**

- A frozen camera (repeated identical, non-black frames) and partial
  occlusion are not detected as dead; they are scored as normal input and, in
  the synthetic data, typically land in `visual_occlusion`.
- The 0.03 / 0.01 limits were chosen for [0, 1] RGB frames from this
  generator; a real night scene can be dark without being dead, so validate
  them on real footage.

## 4. Dropped CAN bus or missing channel

**Symptom.** A whole channel absent from the CSV, a column of NaNs, or long
gaps in all channels.

**Why it matters.** Imputed values look like real readings to the model unless
they are flagged.

**What DriveSentinel does.**

- In `align_sensors_to_frames`, a channel with no valid samples is filled with
  a "healthy nominal" value from `NOMINAL_VALUES` (for example `speed_mps`
  15.0, `accel_x` 0.0, `throttle` 0.3) so the fill does not look like an
  anomaly by itself. The channel is listed in `quality["missing_channels"]`.
- Per frame, a channel counts as missing when no real sample lies within
  `1.5 / fps` seconds (0.15 s at 10 FPS). The `sensor_missing` feature is the
  fraction of the 9 raw channels missing at that frame and is a model input.
- `predict_sequence` adds "sensor channel(s) offline, imputed: ..." whenever
  `missing_channels` is non-empty, so a single dead channel sets
  `needs_review`. Without a quality report it falls back to
  `mean_missing_fraction >= 0.1` (one of nine channels).
- The kinematic residual is forced to 0 on any frame where `speed_mps` or
  `accel_x` is imputed (and on the following frame, since the backward
  difference spans two frames), and `kinematic_check_available` is reported.
  A dead speed or IMU channel therefore cannot masquerade as a sensor
  disagreement.
- `render_sensor_log` takes a whole channel offline in 6% of generated logs
  (`channel_drop_prob`), independent of the label, so the model is trained on
  nominal-filled inputs and `sensor_missing` around 1/9.
- When every channel is missing, `detect_dead_modalities` masks the telemetry
  and the window is scored on the camera only.
- Modality dropout trains the telemetry-masked path, measured as
  `robustness.sensors_failed` in `metrics.json`.

**Residual risk.**

- Training only ever simulates one dead channel per window; two or more dead
  channels (short of all nine) are untested.
- With `speed_mps` or `accel_x` dead, the physics cross-check is unavailable,
  so a real sensor disagreement on the remaining channel goes unflagged by
  the rule.

## 5. Messy telemetry

All handled inside `align_sensors_to_frames`, which resamples the log onto the
camera clock (`start + arange(n_frames) / fps`) and attaches a report to
`df.attrs["quality"]`. The API returns that report as `data_quality`.

| Problem | Handling |
|---|---|
| Irregular or mixed sample rates | Each channel is linearly interpolated (`np.interp`) from its own valid samples onto the frame timestamps. |
| Timestamp jitter | Same interpolation; jitter only shifts sample positions. |
| No `timestamp_s` column | Rows are assumed to be on the camera clock (`arange(len) / fps`). |
| Non-numeric junk | `pd.to_numeric(errors="coerce")` turns it into NaN. Rows with a non-numeric timestamp are dropped. |
| Duplicate timestamps | Counted in `duplicate_timestamps`, then merged with a per-timestamp mean. |
| Unsorted rows | `groupby("timestamp_s", sort=True)` sorts them. |
| NaN cells | Ignored per channel; interpolation uses only valid samples of that channel. |
| Channel entirely missing | Nominal fill, listed in `missing_channels` (see section 4). |
| Physically impossible values | Interpolated values outside `PHYSICAL_RANGES` (for example `brake` outside 0..1, `speed_mps` outside 0..90) are counted in `clipped_values` and clipped. |
| Log does not cover the window | `np.interp` holds the edge value; frames with no sample within 0.15 s are marked missing; `window_covered` is False. |

`data_quality` fields: `n_raw_rows`, `duplicate_timestamps`,
`missing_channels`, `missing_fraction`, `clipped_values`, `window_covered`,
`kinematic_check_available`, `max_abs_kinematic_residual`; the API adds
`video_fps` and `video_fps_mismatch`.

**Residual risk.**

- Clipping is applied after interpolation, so an impossible raw value (for
  example `speed_mps = 500`) still pulls neighbouring interpolated frames
  before the clip. `clipped_values` counts clipped frame-grid values, not raw
  rows.
- `missing_channels`, `window_covered = false`, `clipped_values > 0` and (API
  only) `video_fps_mismatch` each add a `review_reasons` entry.
  `duplicate_timestamps` is reported but not acted on.
- Both the API and `scripts/infer.py` (via `predict_from_manifest`) return
  `data_quality`.
- A CSV whose timestamps are all junk does not fail: every channel is
  nominal-filled, the grid starts at 0, and the result is flagged only through
  the missing fraction. Only a file `pd.read_csv` cannot parse returns 422.

## 6. Clock offset between camera and CAN

**Symptom.** The brake ramp on the telemetry plot starts a few frames before or
after the visible event in the video.

**Why it matters.** With 8-frame windows at 10 FPS, a 0.5 s offset is 5
frames, more than half the window. Fusion and the cross-modal disagreement
check both assume the two streams are aligned.

**What DriveSentinel does.** Nothing automatic. `align_sensors_to_frames`
starts the frame grid at the first sensor timestamp unless `t0` is given. No
caller passes `t0` (dataset, CLI and API all use the default). There is no
cross-correlation, no offset estimation, and no check that the video and the
log refer to the same time span. `window_covered` cannot detect an offset,
because the grid is anchored to the log itself.

**Residual risk.** Silent misalignment. If camera and CAN clocks differ, pass
`t0` explicitly after estimating the offset upstream. A likely symptom is a
cross-modal disagreement on clips where both modalities do contain the event,
but at different frames.

## 7. Threshold miscalibration, class imbalance, distribution shift

**Symptom.** Too many flags on a new fleet, or a recall drop with no change in
AUROC.

**Why it matters.** The fused probability is not calibrated. Its ranking can
be good while any fixed cut-off is wrong for a given base rate.

**What DriveSentinel does.**

- v1.0 used a fixed 0.5. v1.1 tunes the threshold on val with
  `select_threshold`: candidates are the midpoints between consecutive
  distinct val probabilities (plus 0.5), so the cut never sits exactly on a
  val sample; it keeps the F1-optimal one, and on ties keeps the lowest
  (higher recall, because a missed incident is the costly error).
  `calibrate_thresholds` does this separately for the fused, camera-only and
  telemetry-only modes; when a dead modality is auto-masked at serving,
  `predict_sequence` switches to the threshold of the mode actually used. A `min_recall` floor is supported but
  not used by `train`. If val has a single class, it returns 0.5.
- The threshold is stored in the checkpoint and used by `scripts/infer.py`,
  `scripts/evaluate.py` and the API. `/health` reports it.
- `metrics.json` reports test metrics at both 0.5 and the tuned threshold;
  each robustness entry is scored at its own mode's threshold and also
  reports `at_fused_threshold` for comparison.
- `pos_weight = 1.4` in `BCEWithLogitsLoss` gives the anomaly class mild extra
  weight.
- `needs_review` is set when the probability is within 0.1 of the
  threshold, with the reason "score ... is within 0.1 of the threshold ...".
  `needs_review` is true exactly when `review_reasons` is non-empty.

**Residual risk.** The threshold is fitted on a synthetic val split with
`anomaly_rate` 0.40 (`cpu_demo.yaml`). Any real deployment has a different base
rate and different score distribution and needs its own calibration set and
threshold. There is no calibration step (Platt, isotonic) and no drift
monitoring.

## 8. Tiny validation set saturating

**Symptom.** Val F1 reaches 1.0 early and stays there while test F1 is much
lower.

**Why it matters.** In v1.0 the best epoch was chosen by val F1. Val F1 hit
1.0 on 24 samples while test F1 was 0.83. Once F1 saturates, every later epoch
ties, so model selection was effectively arbitrary, and a threshold tuned on
that split was not informative.

**What DriveSentinel does.** `train` selects the best epoch by val loss, which
is continuous and keeps discriminating after F1 saturates. Val F1 and AUROC at
0.5 are still logged per epoch in `history`. The val split was enlarged to 80
sequences in `cpu_demo.yaml` (120 in `default.yaml`).

**Residual risk.** 80 sequences is still small for threshold tuning,
especially per anomaly family (about 6 per family at a 0.40 anomaly rate and 5
families). The threshold can move noticeably between seeds.

## 9. Synthetic-to-real gap

This is the largest residual risk. All metrics produced by this repository are
measured on `generate_synthetic.py` output. They check that the pipeline
(alignment, fusion, masking, threshold tuning, serving) works end to end. They
are not evidence of on-road performance.

Specific differences:

- Frames are drawn road proxies (sky band, asphalt, lane lines) at 64x64.
  Visual anomalies are global effects: red tint, darkening, Gaussian noise,
  lateral lane shift. There are no vehicles, pedestrians, weather, night or
  real optics.
- Event onset and duration are random within the window (at least `T // 3`
  frames), which removes the fixed-position prior v1.0 had, but every event
  still ramps linearly from onset and lies fully inside one window.
- Telemetry is rendered by linear interpolation of clean 10 Hz signals to an
  irregular ~20 Hz log, so it has no content above the camera rate, no
  quantisation, no bus latency and no message-level loss (only cell-level NaN).
- Each window has exactly one family, and labels are perfect.
- Only two sensor-disagreement mechanisms exist (`wheel_slip`, `imu_spike`).

The production system was trained and evaluated on proprietary logs; those
results do not transfer to this code or to these checkpoints.

## 10. Serving failure modes

| Failure | Behaviour in `serving/app.py` |
|---|---|
| Path traversal via upload filename | Uploads are written to fixed names `clip.mp4` and `sensors.csv` inside a `TemporaryDirectory`. Client filenames are used only in error messages. |
| Empty upload | 422 "... is empty". |
| Oversized upload | 413 when an upload exceeds `DRIVESENTINEL_MAX_UPLOAD_MB` (default 50). |
| Undecodable video | `extract_frames` raises `FileNotFoundError` or `RuntimeError`; returned as 422 "could not decode video". |
| Unparseable sensor CSV | Any exception from `align_sensors_to_frames` is returned as 422 "could not parse sensor csv". |
| Missing checkpoint | `load_state` records "checkpoint not found"; `/predict` returns 503 with that reason; `/health` shows `model_loaded: false` and `error`. |
| Old (v1) or corrupt checkpoint | `load_model` raises for `format_version < 2` with "Retrain with `python scripts/train.py` to produce a v2 checkpoint"; the error is shown in `/health` and returned by `/predict` as 503. The process does not crash. |
| Short video | Frames are padded by repeating the last frame up to `sequence_length`. |

**Residual risk.**

- Uploads are streamed to disk in 1 MB chunks, so `DRIVESENTINEL_MAX_UPLOAD_MB`
  bounds both disk use and peak memory.
- `/health` returns HTTP 503 with `status: "degraded"` when no model is loaded,
  so the Dockerfile `HEALTHCHECK` and the compose healthcheck fail as they
  should.
- The uploaded video's frame rate is read with OpenCV; a mismatch with the
  checkpoint's `fps` is reported as `video_fps_mismatch` and a review reason.
  The clip is not resampled, and only the first `sequence_length` frames are
  scored.
- During training only a weights-only snapshot is written
  (`checkpoints/.best_epoch.tmp.pt`); `best.pt` is written once, complete, at
  the end, so a crash cannot leave a half-written `best.pt`.
- No authentication or rate limiting.

## 11. Laptop CPU or memory exhaustion

**Symptom.** The laptop becomes unresponsive during training or ablation, or
the OS kills the job. This happened during v1.1 development: on an 8 GB
laptop with about 2 GB free, three parallel ablation workers were stopped for
low memory. The CPU budget was respected, but RAM was not budgeted.

**What DriveSentinel does.**

- `cpu_thread_budget`: `DRIVESENTINEL_NUM_THREADS` overrides
  `train.num_threads`, which overrides the default of half the logical cores.
  `apply_cpu_budget` also sets one inter-op thread and `cv2.setNumThreads(1)`.
- `scripts/ablate.py` `plan_budget` splits `cores x max_cpu_fraction`
  (default 0.5) into workers and threads so that their product never exceeds
  the budget, **and** caps workers at half of the free RAM
  (`available_memory_gb`, no extra dependency) divided by
  `--mem-per-worker-gb`. Workers are spawned fresh and exit after one variant
  (`max_tasks_per_child=1`), so memory returns to the OS between variants.
  `--max-workers 1` forces sequential runs.
- `TelemetrySequenceDataset` caches each window **as uint8** and converts to
  float32 per access, giving bit-identical model inputs. Measured for the 420
  demo windows: 41 MB cached instead of 165 MB.
- Installing the CPU-only torch wheel on a machine without a GPU cuts per-process
  memory at `import torch` from 522 MB (CUDA build) to 211 MB (measured with
  `peak_memory_mb`). CI and Docker always use the CPU wheel.
- Every training run records `peak_memory_mb` in `metrics.json`.
- Docker: 2 threads via env, one uvicorn worker; `docker-compose.yml` sets
  `cpus: "2"`, `mem_limit: 2g`.

**Residual risk.** The item cache still grows linearly with `*_sequences`
and `frame_size` (about 100 KB per 64x64x8 window). `resnet50` on CPU is
outside the intended budget. Free-RAM detection is a snapshot taken when the
ablation starts; another application growing afterwards is not tracked.

## 12. Train/serve input skew

Training reads `frame_path` `.npy` stacks of raw BGR frames. Serving decodes
an mp4, and the generator writes only `sample_videos = 4` mp4s per split with
the `mp4v` codec. Compression artefacts are therefore present at serving time
but absent during training. With real data, store training frames by decoding
the same video files the service will receive.

---

## Triage checklist for a flagged clip

1. Read `review_reasons` first; every flag carries at least one reason.
2. Check `data_quality` (API): `window_covered` false, a non-empty
   `missing_channels`, or a large `clipped_values` means the telemetry was
   partly imputed or clamped. Discount the telemetry score accordingly.
3. If the reason is a wheel-speed/IMU contradiction, look at `sensor_consistency.worst_frame` on
   the review figure and check for road grade or ABS activity before calling it
   a sensor fault.
4. Compare `modality_scores.camera_only` and `telemetry_only`. If only the
   camera fires, look for lens occlusion, glare or a dark/frozen feed. If only
   the telemetry fires, look for a CAN fault or an event outside the camera
   field of view.
5. Open the review figure (`scripts/infer.py` output) and check that
   `peak_attention_frame` lines up with a visible or kinematic event. Peaks on
   uneventful frames reduce trust in the score.
6. Check camera/CAN alignment by eye: does the brake or steering change on the
   telemetry plot coincide with the frames where it is visible? If not,
   suspect a clock offset (section 6) and re-run with an estimated `t0`.
7. If `video_fps_mismatch` is set, resample the clip to the checkpoint `fps`
   (10) and re-score; also confirm the event falls inside the first
   `sequence_length` frames.
8. Record the outcome with the clip ID, the threshold in use (`/health`) and
   the checkpoint version, so threshold recalibration has labelled data.
