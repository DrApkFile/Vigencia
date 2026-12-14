"""Page timelines kept in SelfGraph's own valid time, so SelfGraph answers "what was true when".

Each spell of a fact is one version of a SelfGraph relation: it takes effect at the spell's first month (the
relation's event_time) and is retired at the month after its last. A later spell of the same value reasserts the
relation as a new version. SelfGraph's range reads (`relations.list(valid_from=, valid_to=)`) then return the facts
true in a question's window, and its point-in-time reads (`as_of`) drive the site's timeline and "what changed" views.

SelfGraph 0.3.1 ends a relation only when another one supersedes it (`max_count` with `contradiction="supersede"`),
which can't say "she left the board in 2004" on its own and breaks on overlapping roles. `end_relations` retires a
relation with no successor through SelfGraph's own retirement code (`retire_relations`), the same way a supersession
does, and keeps every version. It is the gap our upstream proposal fills (briefing/OSS_CONTRIBUTION.md); this module
reaches SelfGraph internals for it, so the selfgraph version is pinned in uv.lock.
"""

from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Any, Final, cast

from selfgraph import SelfGraph
from selfgraph import _ops as _selfgraph_ops  # pyright: ignore[reportPrivateUsage]
from selfgraph.ids import normalize_rel_type, relation_id
from selfgraph.models import Relation

from vigencia.graph import PageTimeline, name_key
from vigencia.question_parse import TimeWindow
from vigencia.store import (
    PAGE_SIZE,
    SUBJECT_TYPE,
    VALUE_TYPE,
    _other_subject_id,  # pyright: ignore[reportPrivateUsage]
    _value_id,  # pyright: ignore[reportPrivateUsage]
    page_entity_id,
    relation_type,
)
from vigencia.timeline import OPEN_END_MONTHS, ChosenFact, DatedFact, ReadPolicy, fact_span, facts_in_window
from vigencia.timeparse import MonthSpan, year_of

_OPS: Any = _selfgraph_ops  # SelfGraph's own write internals, for end_relations only
ENDED_BY: Final = "vigencia:ended"
FIRST_YEAR: Final = 1
LAST_YEAR: Final = 9998


def month_date(index: int) -> datetime:
    return datetime(year_of(index), index % 12 + 1, 1, tzinfo=UTC)


def month_of(moment: datetime) -> int:
    return moment.year * 12 + moment.month - 1


@dataclass(frozen=True)
class Spell:
    """One stretch of time a relation held, merged from the facts that overlap it."""

    from_id: str
    rtype: str
    to_id: str
    span: MonthSpan
    open_ended: bool
    facts: tuple[DatedFact, ...]
    link: str

    @property
    def relation_id(self) -> str:
        return relation_id(self.from_id, normalize_rel_type(self.rtype), self.to_id)

    def payload(self) -> dict[str, object]:
        first = self.facts[0]
        return {
            "from_entity": self.from_id,
            "type": self.rtype,
            "to_entity": self.to_id,
            "event_time": month_date(self.span.first).date().isoformat(),
            "properties": {
                "fact_ids": [fact.fact_id for fact in self.facts],
                "subject": first.subject,
                "value": first.value,
                "ongoing": self.open_ended,
                "source_paragraph": first.source_paragraph_id,
                "sentence": first.source_sentence,
            },
            "evidence": [
                {
                    "source_id": self.link,
                    "chunk_id": fact.source_paragraph_id.rsplit("#", 1)[-1],
                    "quote": fact.source_sentence,
                }
                for fact in self.facts
            ],
        }


def page_spells(timeline: PageTimeline, policy: ReadPolicy) -> tuple[list[dict[str, object]], list[list[Spell]]]:
    """The page's entities, and its spells grouped by relation, each group in time order with overlaps merged.

    Facts with no date, or dates outside years 1 to 9998, are left out: SelfGraph can't place them in valid time.
    """
    page_id = page_entity_id(timeline.link)
    entities: dict[str, dict[str, object]] = {
        page_id: {
            "id": page_id,
            "type": SUBJECT_TYPE,
            "name": timeline.title,
            "aliases": sorted(timeline.names - {timeline.title}),
            "external_ids": {"wikipedia": timeline.link},
        }
    }
    dated: dict[tuple[str, str, str], list[tuple[MonthSpan, DatedFact]]] = {}
    for fact in timeline.facts:
        span = fact_span(fact, policy)
        if span is None or not FIRST_YEAR <= year_of(span.first) <= LAST_YEAR:
            continue
        from_id = page_id if name_key(fact.subject) in timeline.names else _other_subject_id(fact.subject)
        entities.setdefault(from_id, {"id": from_id, "type": SUBJECT_TYPE, "name": fact.subject})
        to_id = _value_id(fact.value)
        entities.setdefault(to_id, {"id": to_id, "type": VALUE_TYPE, "name": fact.value})
        dated.setdefault((from_id, relation_type(fact.relation_label), to_id), []).append((span, fact))
    groups: list[list[Spell]] = []
    for (from_id, rtype, to_id), spans in dated.items():
        spells: list[Spell] = []
        for span, fact in sorted(spans, key=lambda pair: (pair[0], pair[1].fact_id)):
            open_ended = span.last >= span.first + OPEN_END_MONTHS or year_of(span.last) > LAST_YEAR
            last = spells[-1] if spells else None
            if last is not None and (last.open_ended or span.first <= last.span.last):
                spells[-1] = Spell(
                    from_id,
                    rtype,
                    to_id,
                    MonthSpan(last.span.first, max(last.span.last, span.last)),
                    last.open_ended or open_ended,
                    (*last.facts, fact),
                    timeline.link,
                )
            else:
                spells.append(Spell(from_id, rtype, to_id, span, open_ended, (fact,), timeline.link))
        groups.append(spells)
    return list(entities.values()), groups


async def _end(tx: Any, ns: str, endings: list[tuple[str, datetime]]) -> list[Relation]:
    retirements: list[tuple[dict[str, Any], str, datetime]] = []
    for rid, at in endings:
        edge = await _OPS._newest_edge(tx, ns, rid, _OPS._is_relation_type)
        retirements.append((_OPS._unretired(edge, ns, rid, "relation"), ENDED_BY, at))
    return cast(list[Relation], await _OPS.retire_relations(tx, ns, retirements, _OPS.now()))


async def end_relations(graph: SelfGraph, endings: Sequence[tuple[str, datetime]]) -> list[Relation]:
    """Retire each relation at its time with no successor; its versions and evidence stay readable."""
    if not endings:
        return []
    return cast(list[Relation], await graph._write(_end, list(endings)))  # pyright: ignore[reportPrivateUsage]


async def store_timelines_native(
    graph: SelfGraph, timelines: Iterable[PageTimeline], policy: ReadPolicy
) -> tuple[int, int]:
    """Write every spell as a relation version: the n-th spells of all relations go in round n, then end."""
    entity_count = spell_count = 0
    for timeline in timelines:
        entities, groups = page_spells(timeline, policy)
        if not groups:
            continue
        rounds = max(len(group) for group in groups)
        for n in range(rounds):
            spells = [group[n] for group in groups if len(group) > n]
            result = await graph.insert.facts(
                {"entities": entities, "relations": [spell.payload() for spell in spells]}, source_id=timeline.link
            )
            if n == 0:
                entity_count += len(result.entities)
            spell_count += len(spells)
            await end_relations(
                graph,
                [(spell.relation_id, month_date(spell.span.last + 1)) for spell in spells if not spell.open_ended],
            )
    return entity_count, spell_count


def fact_of_version(relation: Relation) -> DatedFact:
    properties = relation.properties
    start = month_of(relation.event_time) if relation.event_time is not None else None
    ended = relation.invalidated_at
    fact_ids = cast(list[str], properties.get("fact_ids") or [relation.id])
    return DatedFact(
        fact_id=f"{fact_ids[0]}@{relation.revision}",
        subject=str(properties.get("subject", "")),
        relation_label=relation.type.lower(),
        value=str(properties.get("value", "")),
        start=start,
        end=month_of(ended) - 1 if ended is not None else None,
        ongoing=ended is None,
        source_paragraph_id=str(properties.get("source_paragraph", "")),
        source_sentence=str(properties.get("sentence", "")),
    )


async def _list(graph: SelfGraph, **filters: object) -> list[Relation]:
    found: list[Relation] = []
    cursor: str | None = None
    while True:
        page = await graph.relations.list(cursor=cursor, limit=PAGE_SIZE, **filters)  # type: ignore[arg-type]
        found.extend(page.items)
        if page.next_cursor is None:
            return found
        cursor = page.next_cursor


async def facts_true_in_window(
    graph: SelfGraph, entity_id: str, relation_label: str, window: TimeWindow
) -> list[DatedFact]:
    """SelfGraph's own range read: the relation versions valid at some time in the question's window.

    "in" and "between" read the window itself, "before" what took effect up to its end, "after" what was valid at
    some time from its start on.
    """
    point = window.span
    rtype = relation_type(relation_label)
    if window.relation in ("in", "between"):
        bounds: dict[str, object] = {"valid_from": month_date(point.first), "valid_to": month_date(point.last + 1)}
    elif window.relation == "before":
        bounds = {"valid_to": month_date(point.last + 1), "valid_mode": "starts"}
    else:
        bounds = {"valid_from": month_date(point.first)}
    versions = await _list(graph, from_entity=entity_id, type=rtype, **bounds)
    return [fact_of_version(version) for version in versions]


async def read_window(
    graph: SelfGraph, entity_id: str, relation_label: str, window: TimeWindow, policy: ReadPolicy
) -> list[ChosenFact]:
    """The facts SelfGraph says were true in the window, ranked by the same rules as the code read (G1)."""
    return facts_in_window(await facts_true_in_window(graph, entity_id, relation_label, window), window, policy)


async def facts_as_of(graph: SelfGraph, entity_id: str, at: datetime) -> list[DatedFact]:
    """Everything SelfGraph says held for the subject at one moment."""
    return [
        fact_of_version(v) for v in await _list(graph, from_entity=entity_id, valid_from=at, valid_to=at.replace(day=2))
    ]


async def all_spells(graph: SelfGraph, entity_id: str) -> list[DatedFact]:
    """Every spell of every relation from the subject: each relation's versions, ended ones included."""
    facts: list[DatedFact] = []
    for relation in await _list(graph, from_entity=entity_id, include_invalidated=True):
        versions = [relation] if relation.revision == 1 else await graph.relations.versions(relation.id)
        facts.extend(fact_of_version(version) for version in versions if version.event_time is not None)
    return facts
