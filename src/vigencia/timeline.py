from collections.abc import Iterable, Sequence
from dataclasses import dataclass, replace
from typing import Final, Literal

from vigencia.question_parse import TimeWindow
from vigencia.timeparse import MonthSpan

OPEN_END_MONTHS: Final = 12 * 200
UndatedEnd = Literal["one_year", "open"]


@dataclass(frozen=True)
class DatedFact:
    fact_id: str
    subject: str
    relation_label: str
    value: str
    start: int | None
    end: int | None
    ongoing: bool
    source_paragraph_id: str
    source_sentence: str


@dataclass(frozen=True)
class ReadPolicy:
    undated_end: UndatedEnd = "one_year"
    before_prefers: Literal["latest_start", "containing_then_latest"] = "containing_then_latest"
    after_prefers: Literal["earliest_end", "containing_then_earliest", "containing_then_latest"] = (
        "containing_then_latest"
    )
    overlap_tie: Literal["earliest_start", "latest_start"] = "latest_start"


@dataclass(frozen=True)
class ChosenFact:
    fact: DatedFact
    span: MonthSpan


def fact_span(fact: DatedFact, policy: ReadPolicy) -> MonthSpan | None:
    if fact.start is None and fact.end is None:
        return None
    if fact.start is None:
        assert fact.end is not None
        return MonthSpan(fact.end, fact.end)
    if fact.end is not None:
        return MonthSpan(fact.start, max(fact.start, fact.end))
    if fact.ongoing or policy.undated_end == "open":
        return MonthSpan(fact.start, fact.start + OPEN_END_MONTHS)
    return MonthSpan(fact.start, fact.start + 11)


def _dated(facts: Iterable[DatedFact], policy: ReadPolicy) -> list[ChosenFact]:
    return [ChosenFact(fact, span) for fact in facts if (span := fact_span(fact, policy)) is not None]


def _overlapping(candidates: Sequence[ChosenFact], window: MonthSpan, policy: ReadPolicy) -> list[ChosenFact]:
    hits = [candidate for candidate in candidates if candidate.span.overlaps(window)]
    start_order = -1 if policy.overlap_tie == "latest_start" else 1
    return sorted(
        hits,
        key=lambda chosen: (-chosen.span.overlap_months(window), start_order * chosen.span.first, chosen.fact.fact_id),
    )


def facts_in_window(facts: Iterable[DatedFact], window: TimeWindow, policy: ReadPolicy) -> list[ChosenFact]:
    candidates = _dated(facts, policy)
    point = window.span
    if window.relation in ("in", "between"):
        return _overlapping(candidates, point, policy)
    if window.relation == "before":
        earlier = [c for c in candidates if c.span.first <= point.last]
        containing = [c for c in earlier if c.span.overlaps(point)]
        pool = containing if policy.before_prefers == "containing_then_latest" and containing else earlier
        return sorted(pool, key=lambda chosen: (-chosen.span.first, -chosen.span.last, chosen.fact.fact_id))
    later = [c for c in candidates if c.span.last >= point.first]
    containing = [c for c in later if c.span.overlaps(point)]
    if policy.after_prefers == "containing_then_latest" and containing:
        return sorted(containing, key=lambda chosen: (-chosen.span.first, chosen.fact.fact_id))
    pool = containing if policy.after_prefers == "containing_then_earliest" and containing else later
    return sorted(pool, key=lambda chosen: (chosen.span.last, chosen.span.first, chosen.fact.fact_id))


def shuffled_dates(facts: Sequence[DatedFact], order: Sequence[int]) -> list[DatedFact]:
    if sorted(order) != list(range(len(facts))):
        raise ValueError("order must be a permutation of the facts")
    return [
        replace(fact, start=facts[source].start, end=facts[source].end, ongoing=facts[source].ongoing)
        for fact, source in zip(facts, order, strict=True)
    ]
