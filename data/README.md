# Data

```
data/
  raw/          private / licensed dumps (gitignored)
  processed/    output of scripts/prepare_data.py
    frames/{split}/seq_XXXX.npy
    sensors/{split}/seq_XXXX.csv
    videos/{split}/seq_XXXX.mp4     # first few sequences only
    manifest_{split}.csv
  samples/      a few checked-in mp4 clips
```

Manifest columns: `sequence_id, split, frame_path, video_path, sensor_path,
label, anomaly_type, n_frames`.

The trainer reads `frame_path` (.npy) when present and falls back to
OpenCV decode of `video_path` for real camera files.
