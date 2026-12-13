"""Paired comparisons on per-question scores: bootstrap CIs on the mean difference, McNemar's exact test on 0/1."""

import math
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Final

import numpy as np

from vigencia.config import BOOTSTRAP_RESAMPLES, SEED

RESAMPLE_CHUNK: Final = 500


@dataclass(frozen=True)
class PairedComparison:
    questions: int
    em_difference: float
    ci_low: float
    ci_high: float
    only_first_right: int
    only_second_right: int
    mcnemar_p: float


def compare_paired(
    first: Sequence[int], second: Sequence[int], resamples: int = BOOTSTRAP_RESAMPLES, seed: int = SEED
) -> PairedComparison:
    """0/1 correctness for the same questions in the same order; the difference is first minus second."""
    if len(first) != len(second) or not first:
        raise ValueError("paired comparison needs two equal, non-empty sequences")
    differences = [a - b for a, b in zip(first, second, strict=True)]
    low, high = bootstrap_mean_ci(differences, resamples, seed)
    only_first = sum(1 for d in differences if d == 1)
    only_second = sum(1 for d in differences if d == -1)
    return PairedComparison(
        questions=len(differences),
        em_difference=round(100 * sum(differences) / len(differences), 2),
        ci_low=round(100 * low, 2),
        ci_high=round(100 * high, 2),
        only_first_right=only_first,
        only_second_right=only_second,
        mcnemar_p=mcnemar_exact_p(only_first, only_second),
    )


@dataclass(frozen=True)
class PairedDifference:
    questions: int
    difference: float
    ci_low: float
    ci_high: float


def bootstrap_mean_ci(differences: Sequence[float], resamples: int, seed: int) -> tuple[float, float]:
    """95% percentile bootstrap interval for the mean of per-question differences."""
    values = np.array(differences, dtype=np.float64)
    count = len(values)
    rng = np.random.default_rng(seed)
    chunks = [
        values[rng.integers(0, count, size=(min(RESAMPLE_CHUNK, resamples - done), count))].mean(axis=1)
        for done in range(0, resamples, RESAMPLE_CHUNK)
    ]
    means = np.sort(np.concatenate(chunks))
    return float(means[int(0.025 * resamples)]), float(means[min(resamples - 1, int(0.975 * resamples))])


def compare_paired_scores(
    first: Sequence[int], second: Sequence[int], resamples: int = BOOTSTRAP_RESAMPLES, seed: int = SEED
) -> PairedDifference:
    """Any per-question score (the trust score's -1, 0 or +1) for the same questions in the same order,
    as a percentage; the difference is first minus second."""
    if len(first) != len(second) or not first:
        raise ValueError("paired comparison needs two equal, non-empty sequences")
    differences = [a - b for a, b in zip(first, second, strict=True)]
    low, high = bootstrap_mean_ci(differences, resamples, seed)
    return PairedDifference(
        questions=len(differences),
        difference=round(100 * sum(differences) / len(differences), 2),
        ci_low=round(100 * low, 2),
        ci_high=round(100 * high, 2),
    )


def mcnemar_exact_p(only_first: int, only_second: int) -> float:
    """Two-sided exact binomial test on the discordant pairs."""
    discordant = only_first + only_second
    if discordant == 0:
        return 1.0
    smaller = min(only_first, only_second)
    tail = sum(math.comb(discordant, k) for k in range(smaller + 1)) / 2**discordant
    return min(1.0, 2 * tail)
