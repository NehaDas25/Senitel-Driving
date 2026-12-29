# Data schema

This is the input contract for training and serving. The synthetic generator
(`src/drive_sentinel/data/generate_synthetic.py`) writes data in this format,
and adapters for real logs should produce the same files and columns.

## Streams and rates

| Stream | Rate | Format |
|---|---|---|
| Camera | 10 FPS (`data.fps`) | mp4, or a cached `.npy` stack of shape `(T, H, W, 3)`, uint8 BGR |
| Telemetry (CAN / IMU / GPS) | irregular, about 20 Hz (`SENSOR_LOG_HZ = 20.0`) | CSV, one row per logged sample |

One example is a window of `T = sequence_length = 8` frames (0.8 s at 10 FPS)
plus the telemetry covering it. Telemetry is resampled onto the camera clock
by `align_sensors_to_frames`, so the model sees one 11-value row per frame.

The synthetic telemetry log (`render_sensor_log`) is generated as follows:

- sample times `k / 20 s` plus Gaussian jitter with standard deviation 0.01 s,
  clipped to the window and sorted, rounded to 4 decimals;
- values linearly interpolated from the clean per-frame signals;
- each cell independently set to NaN with probability 0.03 (about 3% dropped
  cells per channel);
- with probability 0.06 one whole channel is offline for the window (all NaN),
  independent of the label, to simulate a dead sensor.

## Telemetry CSV columns (raw)

| Column | Unit | Source analogue | Valid range (`PHYSICAL_RANGES`) | Nominal fill (`NOMINAL_VALUES`) |
|---|---|---|---|---|
| `timestamp_s` | s | log clock | n/a | `arange(n) / fps` if the column is absent |
| `speed_mps` | m/s | wheel speed | 0 to 90 | 15.0 |
| `accel_x` | m/s^2 | IMU longitudinal | -15 to 15 | 0.0 |
| `accel_y` | m/s^2 | IMU lateral | -15 to 15 | 0.0 |
| `yaw_rate` | rad/s | gyro | -3 to 3 | 0.0 |
| `steering` | normalised | steering rack | -1.5 to 1.5 | 0.0 |
| `brake` | 0 to 1 | brake pressure proxy | 0 to 1 | 0.0 |
| `throttle` | 0 to 1 | accelerator pedal | 0 to 1 | 0.3 |
| `gps_quality` | 0 to 1 | inverted HDOP | 0 to 1 | 0.9 |
| `camera_clarity` | 0 to 1 | blur / exposure score | 0 to 1 | 0.9 |

Any column may be missing, contain NaN or contain non-numeric values. Rows may
be unsorted or share timestamps. See `failure_modes.md` section 5 for how each
case is handled.

Note that `camera_clarity` is an image-quality score produced upstream from
the camera, but it travels in the telemetry CSV and is therefore part of the
telemetry modality as far as the model and the modality masks are concerned.

## Derived columns (added by `align_sensors_to_frames`)

| Column | Unit | Definition |
|---|---|---|
| `speed_accel_residual` | m/s^2 | `kinematic_residual`: backward-difference `d(speed_mps)/dt` minus `accel_x`, averaged over the current and previous frame. Near 0 when wheel speed and IMU agree. |
| `sensor_missing` | 0 to 1 | Fraction of the 9 raw channels with no real sample within `1.5 / fps` s (0.15 s) of the frame. Entirely missing channels count as missing on every frame. |

The model input is `FEATURE_COLUMNS` = the 9 raw channels followed by these 2,
in that order: shape `(T, 11)`. The order is stored in the checkpoint under
`data_config.feature_columns`.

## Manifest

One manifest per split: `manifest_{train,val,test}.csv`.

| Column | Type | Notes |
|---|---|---|
| `sequence_id` | string | `seq_0000`, ... |
| `split` | string | `train`, `val` or `test` |
| `frame_path` | path | `.npy` frame stack; preferred by the dataset when the file exists |
| `video_path` | path or empty | mp4; the generator writes one for the first 4 sequences of each split only. Used when `frame_path` is absent. |
| `sensor_path` | path | raw telemetry CSV |
| `label` | 0 or 1 | 1 = anomalous window |
| `anomaly_type` | string | `normal` or one of the families below |
| `n_frames` | int | frames in the window |

Relative paths are resolved against the working directory, or against the
dataset `root` if one is given. A companion `manifest_{split}.json` records
`n`, `anomaly_rate_target`, `anomaly_rate_actual`, `class_counts`,
`camera_fps` and `sensor_log_hz`.

Generated layout under `data/processed/`:

```
frames/{split}/seq_XXXX.npy
videos/{split}/seq_XXXX.mp4
sensors/{split}/seq_XXXX.csv
manifest_{split}.csv
manifest_{split}.json
```

## Anomaly taxonomy

Anomalous windows are drawn with probability `anomaly_rate` (0.40 in
`cpu_demo.yaml`, 0.35 in `default.yaml`), and the family is chosen uniformly.
The event onset and duration are random (at least `T // 3` frames, always
inside the window), and the event ramps linearly with `phase` up to 1.0.

Background on every window: longitudinal acceleration `0.6 sin(t/3 + phi)`
plus noise, small Gaussian yaw, steering and lateral acceleration, and with
probability 0.2 a 3-frame GPS dropout ("tunnel") with `gps_quality` around 0.3.

| Family | Camera signature | Telemetry signature | Expected to be caught by |
|---|---|---|---|
| `normal` | clean road scene | background only; possible tunnel GPS dropout | n/a (false-alarm rate) |
| `hard_brake` | red tint up to 0.55 (brake-light cue) | true acceleration to -6.0 m/s^2, `brake` to 0.85, `throttle` 0.03; wheel speed and IMU stay consistent | both; telemetry is the stronger signal |
| `near_collision_kinematics` | red tint up to 0.35 plus image noise up to 0.2 | acceleration to -3.5 m/s^2, `brake` to 0.7; consistent sensors | both; weaker than `hard_brake` on each |
| `erratic_steer` | lane lines shift sideways (lane wobble up to 0.9) | `yaw_rate`, `steering` and `accel_y` variance rise (std up to 0.55, 0.7 and 0.4) | both |
| `sensor_disagreement` | none | either `wheel_slip` (wheel speed offset up to +8.0 m/s while IMU is unchanged) or `imu_spike` (`accel_x` offset up to +/-4.0 m/s^2 while wheel speed is unchanged); shows up in `speed_accel_residual` | telemetry only; the `kinematic_residual` rule catches most `wheel_slip` cases, weaker `imu_spike` cases rely on the model |
| `visual_occlusion` | frames darkened up to 75% with heavy noise | `camera_clarity` drops to about 0.15 for the whole event; kinematics normal | camera; also visible to the telemetry modality through `camera_clarity` |

The ablation runner (`scripts/ablate.py`) measures the per-family flag rate of
fusion, camera-only and telemetry-only models; results are in
`reports/ablation.json`.

## Data-quality report

`align_sensors_to_frames` attaches a report to `df.attrs["quality"]`. The API
returns it as `data_quality` in the `/predict` response.

| Field | Meaning |
|---|---|
| `n_raw_rows` | rows in the CSV as read, before any cleaning |
| `duplicate_timestamps` | rows whose timestamp repeated an earlier one (merged by mean) |
| `missing_channels` | raw channels with no valid sample, nominal-filled |
| `missing_fraction` | fraction of (frame, channel) cells with no real sample within 0.15 s |
| `clipped_values` | frame-grid values outside `PHYSICAL_RANGES`, clipped |
| `window_covered` | whether the log spans the whole frame grid (within 0.15 s at each end) |
| `kinematic_check_available` | false when `speed_mps` or `accel_x` is imputed on every frame (residual forced to 0) |
| `max_abs_kinematic_residual` | maximum absolute `speed_accel_residual` over the window, m/s^2 |
| `video_fps`, `video_fps_mismatch` | API only: uploaded clip frame rate and whether it differs from the checkpoint `fps` |

## Public datasets this schema can wrap

If you have the rights to use them, adapters can target camera + CAN/IMU
datasets such as [nuScenes](https://www.nuscenes.org/) (camera + CAN bus
expansion), [BDD100K](https://bdd-data.berkeley.edu/) (video + IMU/GPS) or
Honda HDD. Adapters belong in `src/drive_sentinel/data/` and should emit the
same manifest columns and CSV columns so training code does not change. Real
logs will usually need an explicit camera/CAN clock offset (`t0`), which the
current pipeline does not estimate.
