PY ?= uv run --frozen python
export UV_PROJECT_ENVIRONMENT ?= .venv

.PHONY: data test lint hydradb import eval eval-live

data:
	$(PY) scripts/fetch_data.py

test:
	uv run --frozen pytest -q

lint:
	uv run --frozen ruff check src tests scripts
	uv run --frozen ruff format --check src tests scripts
	uv run --frozen pyright

hydradb:
	bash scripts/hydradb_node.sh

import:
	$(PY) scripts/import_batch.py $(ZIP) --batch $(BATCH)

eval:
	$(PY) scripts/run_eval.py --batch dev1 --split dev.hard --part-chars 12000
