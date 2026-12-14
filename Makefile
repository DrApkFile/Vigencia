PY ?= uv run --frozen python
export UV_PROJECT_ENVIRONMENT ?= .venv

.PHONY: data test lint hydradb import eval eval-live site snapshot mcp

data:
	$(PY) benchmark/scripts/fetch_data.py

test:
	uv run --frozen pytest -q

lint:
	uv run --frozen ruff check src tests scripts benchmark/scripts app
	uv run --frozen ruff format --check src tests scripts benchmark/scripts app
	uv run --frozen pyright

hydradb:
	bash scripts/hydradb_node.sh

import:
	$(PY) benchmark/scripts/import_batch.py $(ZIP) --batch $(BATCH)

eval:
	$(PY) benchmark/scripts/run_eval.py --batch dev1 --set dev
	$(PY) benchmark/scripts/run_eval.py --batch test1 --set test
	$(PY) benchmark/scripts/run_eval.py --batch test1 --set dev
	$(PY) benchmark/scripts/native_read.py score --set dev
	$(PY) benchmark/scripts/native_read.py score --set test
	$(PY) benchmark/scripts/g1plus.py score --set dev
	$(PY) benchmark/scripts/g1plus.py score --set test
	test -f benchmark/data/work/batches/test1/requests.jsonl || $(PY) benchmark/scripts/build_batch.py --batch test1
	$(PY) benchmark/scripts/cost_latency.py --batch test1 --set test
	$(PY) benchmark/scripts/changed_answers.py --batch test1 --set test --split test.hard
	$(PY) benchmark/scripts/by_type.py --set test

# The site's preloaded timelines and benchmark answers, from cached runs (BATCHES like dev1:dev; RESULTS_ONLY like test1:test shows scores without loading those people)
snapshot:
	$(PY) scripts/build_site_snapshot.py $(BATCHES) --results-only $(RESULTS_ONLY)

# The site on http://localhost:7860, with HydraDB started on a fresh store
site:
	uv sync --frozen --extra site
	VIGENCIA_PYTHON_BIN=$(UV_PROJECT_ENVIRONMENT)/bin bash app/start.sh

# SelfGraph's MCP server over the running site's graph, read only, for an AI assistant (stdio)
mcp:
	uv sync --frozen --extra site --extra mcp
	VIGENCIA_PYTHON_BIN=$(UV_PROJECT_ENVIRONMENT)/bin bash scripts/mcp_server.sh
