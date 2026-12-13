"""Paired comparisons on per-question correctness: bootstrap CI on the EM difference and McNemar's exact test."""

import math
import random
from collections.abc import Sequence
from dataclasses import dataclass

from vigencia.config import BOOTSTRAP_RESAMPLES, SEED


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
    count = len(first)
    differences = [a - b for a, b in zip(first, second, strict=True)]
    rng = random.Random(seed)
    means = sorted(sum(differences[rng.randrange(count)] for _ in range(count)) / count for _ in range(resamples))
    low, high = means[int(0.025 * resamples)], means[min(resamples - 1, int(0.975 * resamples))]
    only_first = sum(1 for d in differences if d == 1)
    only_second = sum(1 for d in differences if d == -1)
    return PairedComparison(
        questions=count,
        em_difference=round(100 * sum(differences) / count, 2),
        ci_low=round(100 * low, 2),
        ci_high=round(100 * high, 2),
        only_first_right=only_first,
        only_second_right=only_second,
        mcnemar_p=mcnemar_exact_p(only_first, only_second),
    )


def mcnemar_exact_p(only_first: int, only_second: int) -> float:
    """Two-sided exact binomial test on the discordant pairs."""
    discordant = only_first + only_second
    if discordant == 0:
        return 1.0
    smaller = min(only_first, only_second)
    tail = sum(math.comb(discordant, k) for k in range(smaller + 1)) / 2**discordant
    return min(1.0, 2 * tail)
