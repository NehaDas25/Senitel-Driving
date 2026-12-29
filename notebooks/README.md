# Notebooks

The supported interface is the CLI (`scripts/`). If you want an
exploratory notebook:

1. `make data`
2. Open a notebook that reads `data/processed/manifest_train.csv`
3. Plot class balance and a few sensor traces
4. Load `checkpoints/best.pt` via `drive_sentinel.infer.load_model`

Keeping training out of notebooks keeps the repo reviewable and CI-friendly.
