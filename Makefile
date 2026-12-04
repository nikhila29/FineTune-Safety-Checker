# Shortcuts for the common commands. `make help` lists them.
PY ?= .venv/bin/python
CONFIG ?= configs/train.yaml
ADAPTER ?= artifacts/final_adapter
# Same folder the Kaggle bundle unzips into; these reports back the README numbers and are committed.
REPORTS ?= artifacts/reports

.PHONY: help install data train eval-base eval-finetuned report serve test lint smoke docker-build docker-run kaggle-zip bench

help:
	@grep -E '^[a-z-]+:.*?## ' $(MAKEFILE_LIST) | awk 'BEGIN {FS = ":.*?## "}; {printf "  %-16s %s\n", $$1, $$2}'

install: ## create .venv and install everything (train + serve + dev)
	python3 -m venv .venv && $(PY) -m pip install -U pip && $(PY) -m pip install -e ".[train,serve,dev]"

data: ## download + clean + balance the dataset
	$(PY) -m safety_checker.data --config $(CONFIG)

train: ## fine-tune (needs a CUDA GPU for the default 4-bit config)
	$(PY) -m safety_checker.train --config $(CONFIG)

eval-base: ## score the base model (the BEFORE number)
	$(PY) -m safety_checker.evaluate --config $(CONFIG) --output $(REPORTS)/base.json

eval-finetuned: ## score base + adapter (the AFTER number)
	$(PY) -m safety_checker.evaluate --config $(CONFIG) --adapter $(ADAPTER) --output $(REPORTS)/finetuned.json

report: ## before/after markdown table
	$(PY) -m safety_checker.report $(REPORTS)/base.json $(REPORTS)/finetuned.json --output $(REPORTS)/results.md

serve: ## run the API on http://127.0.0.1:8000 (docs at /docs)
	SC_ADAPTER_PATH=$(ADAPTER) $(PY) -m safety_checker.api

test: ## unit + API tests (no model download needed)
	$(PY) -m pytest -q

lint:
	$(PY) -m ruff check src tests

smoke: ## end-to-end pipeline on a laptop with a tiny model (proves the code runs, not a useful model)
	$(PY) -m safety_checker.data --config configs/smoke.yaml
	$(PY) -m safety_checker.train --config configs/smoke.yaml
	$(PY) -m safety_checker.evaluate --config configs/smoke.yaml --adapter outputs/smoke/final_adapter --output outputs/smoke/eval.json

docker-build:
	docker build -t safety-checker .

docker-run:
	docker run --rm -p 8000:8000 -v "$(PWD)/$(ADAPTER):/models/adapter:ro" -v hf-cache:/home/app/.cache/huggingface safety-checker

kaggle-zip: ## source-only zip to upload as a Kaggle Dataset (if you don't use GitHub)
	mkdir -p dist && rm -f dist/finetune_safety_checker.zip
	zip -rq dist/finetune_safety_checker.zip pyproject.toml README.md configs src notebooks tests Makefile Dockerfile -x "*/__pycache__/*" "*.egg-info/*"
	@echo "Upload dist/finetune_safety_checker.zip on Kaggle: Add Input -> Upload -> New Dataset"

bench: ## latency / throughput of the running API (start `make serve` first)
	$(PY) scripts/benchmark_api.py --output artifacts/reports/api_benchmark.json
