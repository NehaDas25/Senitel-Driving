# Contributing

1. Keep the public generator schema stable (`SENSOR_COLUMNS`, manifest
   columns). Adapters for real datasets should emit that schema.
2. New model variants go under `src/drive_sentinel/models/` and must pass
   `tests/test_model.py` shape checks.
3. Do not commit raw videos, checkpoints larger than ~25 MB, or any
   artifact that could contain real driver / location data.
4. Run `PYTHONPATH=src python -m pytest tests -q` before opening a PR.
