# DriveSentinel task runner (Linux / macOS / Git Bash).
# On Windows without make, use:  python scripts/run_pipeline.py --config configs/cpu_demo.yaml
.PHONY: help demo data train eval infer ablate test lint serve docker-build docker-up clean

PYTHON  ?= python
CONFIG  ?= configs/cpu_demo.yaml
CKPT    ?= checkpoints/best.pt
DATA    ?= data/processed
PORT    ?= 8080
IMAGE   ?= drive-sentinel:latest
CPU_FRACTION ?= 0.5

export PYTHONPATH := src$(if $(PYTHONPATH),:$(PYTHONPATH),)
export DRIVESENTINEL_NUM_THREADS ?= 2

help:
	@echo "Targets: demo data train eval infer ablate test lint serve docker-build docker-up clean"
	@echo "Vars:    CONFIG=$(CONFIG) CKPT=$(CKPT) PYTHON=$(PYTHON) DRIVESENTINEL_NUM_THREADS=$(DRIVESENTINEL_NUM_THREADS)"

demo:
	$(PYTHON) scripts/run_pipeline.py --config $(CONFIG)

data:
	$(PYTHON) scripts/prepare_data.py --config $(CONFIG) --out $(DATA)

train:
	$(PYTHON) scripts/train.py --config $(CONFIG) --data $(DATA)

eval:
	$(PYTHON) scripts/evaluate.py --config $(CONFIG) --ckpt $(CKPT) --manifest $(DATA)/manifest_test.csv

infer:
	$(PYTHON) scripts/infer.py --ckpt $(CKPT) --manifest $(DATA)/manifest_test.csv --index 0

ablate:
	$(PYTHON) scripts/ablate.py --config $(CONFIG) --max-cpu-fraction $(CPU_FRACTION)

test:
	$(PYTHON) -m pytest -q

lint:
	$(PYTHON) -m ruff check .

serve:
	DRIVESENTINEL_CKPT=$(CKPT) $(PYTHON) -m uvicorn drive_sentinel.serving.app:app --host 127.0.0.1 --port $(PORT)

docker-build:
	docker build -t $(IMAGE) .

docker-up:
	docker compose up --build

# Removes regenerated data and scratch outputs. Does NOT delete the committed
# checkpoints/best.pt or reports/ (they ship with the repo).
clean:
	rm -rf $(DATA) artifacts .pytest_cache .ruff_cache
	find . -path ./.venv -prune -o -type d -name __pycache__ -exec rm -rf {} + 2>/dev/null || true
