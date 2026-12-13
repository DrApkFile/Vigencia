from pathlib import Path
from typing import Final

PRODUCT_NAME: Final = "Vigencia"
PRODUCT_TAGLINE: Final = "Dated answers with the source sentence, and a warning when the fact had already ended."

REPO_ROOT: Final = Path(__file__).resolve().parents[2]
BENCHMARK_DIR: Final = REPO_ROOT / "benchmark"
RAW_DATA_DIR: Final = BENCHMARK_DIR / "data" / "raw"
WORK_DIR: Final = BENCHMARK_DIR / "data" / "work"
CACHE_DIR: Final = BENCHMARK_DIR / "cache"
EVIDENCE_DIR: Final = BENCHMARK_DIR / "evidence"
VENDORED_SCORER: Final = REPO_ROOT / "vendor" / "timeqa" / "utils.py"

SEED: Final = 1337
BOOTSTRAP_RESAMPLES: Final = 10_000
NOT_ON_RECORD: Final = "not on record"
