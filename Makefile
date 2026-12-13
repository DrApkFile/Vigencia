PY ?= uv run --frozen python
export UV_PROJECT_ENVIRONMENT ?= .venv

.PHONY: data test lint eval eval-live

data:
	$(PY) scripts/fetch_data.py

test:
	uv run --frozen pytest -q

lint:
	uv run --frozen ruff check src tests scripts
	uv run --frozen ruff format --check src tests scripts
	uv run --frozen pyright
