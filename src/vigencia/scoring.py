import hashlib
import importlib.util
from collections.abc import Callable
from functools import cache
from types import ModuleType
from typing import cast

from vigencia.config import NOT_ON_RECORD, VENDORED_SCORER
from vigencia.data_pins import SCORER_SHA256


class ScorerHashMismatchError(RuntimeError):
    pass


@cache
def _official_scorer() -> ModuleType:
    actual = hashlib.sha256(VENDORED_SCORER.read_bytes()).hexdigest()
    if actual != SCORER_SHA256:
        raise ScorerHashMismatchError(f"vendored TimeQA scorer hash {actual} differs from pinned {SCORER_SHA256}")
    spec = importlib.util.spec_from_file_location("timeqa_official_utils", VENDORED_SCORER)
    if spec is None or spec.loader is None:
        raise ScorerHashMismatchError("vendored TimeQA scorer could not be loaded")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def prediction_for_scorer(answer: str) -> str:
    return "" if answer.strip().lower() == NOT_ON_RECORD else answer


def exact_and_f1(prediction: str, targets: tuple[str, ...]) -> tuple[int, float]:
    scorer = _official_scorer()
    compute_exact = cast(Callable[[str, str], int], scorer.compute_exact)
    compute_f1 = cast(Callable[[str, str], float], scorer.compute_f1)
    scored = prediction_for_scorer(prediction)
    return (
        max(compute_exact(target, scored) for target in targets),
        max(float(compute_f1(target, scored)) for target in targets),
    )


def normalize(text: str) -> str:
    return cast(Callable[[str], str], _official_scorer().normalize_answer)(text)
