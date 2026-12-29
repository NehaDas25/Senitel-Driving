import numpy as np
import pandas as pd

from drive_sentinel.data.generate_synthetic import SENSOR_COLUMNS, generate_sequence, render_sensor_log
from drive_sentinel.data.preprocess import (
    FEATURE_COLUMNS,
    NOMINAL_VALUES,
    align_sensors_to_frames,
    frames_to_tensor,
)


def _clean_log(seq_len=8, anomalous=False, kind=None, seed=1):
    rng = np.random.default_rng(seed)
    frames, sensors, _, _ = generate_sequence(rng, seq_len, 32, anomalous, kind)
    df = pd.DataFrame(sensors, columns=SENSOR_COLUMNS)
    df.insert(0, "timestamp_s", np.arange(seq_len) / 10.0)
    return frames, sensors, df


def test_generate_sequence_shapes():
    rng = np.random.default_rng(0)
    frames, sensors, label, kind = generate_sequence(rng, 8, 32, True, "hard_brake")
    assert frames.shape == (8, 32, 32, 3)
    assert sensors.shape == (8, len(SENSOR_COLUMNS))
    assert label == 1 and kind == "hard_brake"


def test_align_and_tensor(tmp_path):
    frames, _, df = _clean_log()
    csv = tmp_path / "s.csv"
    df.to_csv(csv, index=False)
    aligned = align_sensors_to_frames(csv, n_frames=8)
    assert list(aligned.columns[1:]) == FEATURE_COLUMNS
    assert aligned.attrs["quality"]["missing_channels"] == []
    tensor = frames_to_tensor(frames)
    assert tensor.shape == (8, 3, 32, 32)
    assert 0.0 <= tensor.min() and tensor.max() <= 1.0


def test_irregular_log_with_nans_is_resampled_onto_camera_clock():
    rng = np.random.default_rng(3)
    _, sensors, _, _ = generate_sequence(rng, 8, 32, False, None)
    log = render_sensor_log(rng, sensors, drop_rate=0.2)
    assert log[SENSOR_COLUMNS].isna().any().any()
    aligned = align_sensors_to_frames(log, n_frames=8)
    assert len(aligned) == 8
    assert not aligned[FEATURE_COLUMNS].isna().any().any()
    np.testing.assert_allclose(aligned["speed_mps"], sensors[:, 0], atol=0.5)


def test_missing_channel_gets_nominal_fill_and_flag():
    _, _, df = _clean_log()
    aligned = align_sensors_to_frames(df.drop(columns=["gps_quality"]), n_frames=8)
    assert aligned.attrs["quality"]["missing_channels"] == ["gps_quality"]
    assert (aligned["gps_quality"] == NOMINAL_VALUES["gps_quality"]).all()
    assert np.allclose(aligned["sensor_missing"], 1 / len(SENSOR_COLUMNS))


def test_unsorted_duplicate_and_out_of_range_rows():
    _, _, df = _clean_log()
    df.loc[2, "brake"] = 1.7  # impossible pedal value
    messy = pd.concat([df, df.iloc[[3]]]).sample(frac=1.0, random_state=0)
    aligned = align_sensors_to_frames(messy, n_frames=8)
    q = aligned.attrs["quality"]
    assert q["duplicate_timestamps"] == 1
    assert q["clipped_values"] >= 1
    assert aligned["brake"].max() <= 1.0
    assert aligned["timestamp_s"].is_monotonic_increasing


def test_kinematic_residual_exposes_sensor_disagreement():
    rng = np.random.default_rng(11)
    worst = {}
    for kind, anomalous in (("normal", False), ("sensor_disagreement", True), ("hard_brake", True)):
        vals = []
        for _ in range(20):
            _, s, _, _ = generate_sequence(rng, 8, 16, anomalous, None if kind == "normal" else kind)
            df = pd.DataFrame(s, columns=SENSOR_COLUMNS)
            vals.append(np.abs(align_sensors_to_frames(df, n_frames=8)["speed_accel_residual"]).max())
        worst[kind] = float(np.median(vals))
    # Healthy sensors agree, even under a real hard brake...
    assert worst["normal"] < 2.0 and worst["hard_brake"] < 2.5
    # ...a disagreement fault does not.
    assert worst["sensor_disagreement"] > 3.0


def test_dead_speed_channel_is_not_reported_as_disagreement():
    rng = np.random.default_rng(4)
    _, s, _, _ = generate_sequence(rng, 8, 16, True, "hard_brake")
    df = pd.DataFrame(s, columns=SENSOR_COLUMNS).drop(columns=["speed_mps"])
    aligned = align_sensors_to_frames(df, n_frames=8)
    assert (aligned["speed_accel_residual"] == 0).all()
    assert aligned.attrs["quality"]["kinematic_check_available"] is False


def test_whole_channel_dropout_happens_in_generated_logs():
    rng = np.random.default_rng(0)
    _, s, _, _ = generate_sequence(rng, 8, 16, False, None)
    logs = [render_sensor_log(rng, s, channel_drop_prob=1.0) for _ in range(5)]
    assert all(log[SENSOR_COLUMNS].isna().all().sum() == 1 for log in logs)
