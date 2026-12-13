"""Page timelines stored in HydraDB through SelfGraph, and read back as dated facts.

SelfGraph keeps one relation per (subject, type, value), so a second spell at the same team would overwrite the
first. Each relation therefore carries every spell of that value in a `spells` list property; reading expands it.
"""

import hashlib
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Final, cast

from selfgraph import HydraDBStore, SelfGraph

from vigencia.graph import PageTimeline, name_key
from vigencia.timeline import DatedFact
from vigencia.timeparse import year_of

BOLT_URL: Final = "bolt://127.0.0.1:7687"
TOKEN_FILE: Final = Path.home() / ".vigencia" / "hydradb" / "auth-token"
SUBJECT_TYPE: Final = "Subject"
VALUE_TYPE: Final = "Value"
PAGE_SIZE: Final = 200
Refusal = str


def _digest(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:24]


def page_entity_id(link: str) -> str:
    return f"subject:p{_digest(link)}"


def _other_subject_id(name: str) -> str:
    return f"subject:n{_digest(name_key(name))}"


def _value_id(value: str) -> str:
    return f"value:v{_digest(name_key(value))}"


def relation_type(label: str) -> str:
    return label.upper()


def open_graph(namespace: str) -> SelfGraph:
    token = TOKEN_FILE.read_text(encoding="utf-8").strip()
    return SelfGraph(store=HydraDBStore(BOLT_URL, auth=token), namespace=namespace, resolver="exact", redact=False)


@dataclass(frozen=True)
class PagePayload:
    entities: list[dict[str, object]]
    relations: list[dict[str, object]]


def page_payload(timeline: PageTimeline) -> PagePayload:
    aliases = sorted(timeline.names - {timeline.title})
    page_id = page_entity_id(timeline.link)
    entities: dict[str, dict[str, object]] = {
        page_id: {
            "id": page_id,
            "type": SUBJECT_TYPE,
            "name": timeline.title,
            "aliases": aliases,
            "external_ids": {"wikipedia": timeline.link},
        }
    }
    spells: dict[tuple[str, str, str], list[dict[str, object]]] = {}
    evidence: dict[tuple[str, str, str], list[dict[str, object]]] = {}
    for fact in timeline.facts:
        from_id = page_id if name_key(fact.subject) in timeline.names else _other_subject_id(fact.subject)
        entities.setdefault(from_id, {"id": from_id, "type": SUBJECT_TYPE, "name": fact.subject})
        to_id = _value_id(fact.value)
        entities.setdefault(to_id, {"id": to_id, "type": VALUE_TYPE, "name": fact.value})
        key = (from_id, relation_type(fact.relation_label), to_id)
        spell: dict[str, object] = {
            "fact_id": fact.fact_id,
            "subject": fact.subject,
            "value": fact.value,
            "ongoing": fact.ongoing,
            "source_paragraph": fact.source_paragraph_id,
            "sentence": fact.source_sentence,
        }
        if fact.start is not None:
            spell["start"] = fact.start
        if fact.end is not None:
            spell["end"] = fact.end
        spells.setdefault(key, []).append(spell)
        paragraph = fact.source_paragraph_id.rsplit("#", 1)[-1]
        evidence.setdefault(key, []).append(
            {"source_id": timeline.link, "chunk_id": paragraph, "quote": fact.source_sentence}
        )
    relations: list[dict[str, object]] = []
    for key, key_spells in spells.items():
        relation: dict[str, object] = {
            "from_entity": key[0],
            "type": key[1],
            "to_entity": key[2],
            "properties": {"spells": key_spells},
            "evidence": evidence[key],
        }
        starts = [cast(int, s["start"]) for s in key_spells if "start" in s]
        if starts and year_of(min(starts)) >= 1:
            first = min(starts)
            relation["event_time"] = f"{year_of(first):04d}-{first % 12 + 1:02d}-01"
        relations.append(relation)
    return PagePayload(list(entities.values()), relations)


async def store_timelines(graph: SelfGraph, timelines: Iterable[PageTimeline]) -> tuple[int, int]:
    entity_count = relation_count = 0
    for timeline in timelines:
        payload = page_payload(timeline)
        if not payload.relations:
            continue
        result = await graph.insert.facts(
            {"entities": payload.entities, "relations": payload.relations}, source_id=timeline.link
        )
        entity_count += len(result.entities)
        relation_count += len(result.relations)
    return entity_count, relation_count


async def resolve_subject(graph: SelfGraph, subject: str) -> str | Refusal:
    """Exactly one Subject entity whose name or alias matches, or a named refusal."""
    found: set[str] = set()
    for name in dict.fromkeys((subject, name_key(subject))):
        for match in await graph.entities.find(name, type=SUBJECT_TYPE, limit=5):
            found.add(match.entity.id)
    if not found:
        return "subject_not_found"
    return next(iter(found)) if len(found) == 1 else "subject_ambiguous"


async def read_subject_facts(graph: SelfGraph, entity_id: str, relation_label: str | None = None) -> list[DatedFact]:
    facts: list[DatedFact] = []
    cursor: str | None = None
    while True:
        page = await graph.relations.list(
            from_entity=entity_id,
            type=relation_type(relation_label) if relation_label else None,
            cursor=cursor,
            limit=PAGE_SIZE,
        )
        for relation in page.items:
            facts.extend(spells_as_facts(relation.type, relation.properties.get("spells")))
        if page.next_cursor is None:
            return sorted(facts, key=lambda fact: fact.fact_id)
        cursor = page.next_cursor


def spells_as_facts(stored_type: str, raw_spells: object) -> Sequence[DatedFact]:
    if not isinstance(raw_spells, list):
        return []
    facts: list[DatedFact] = []
    for raw in cast(list[object], raw_spells):
        if not isinstance(raw, dict):
            continue
        spell = cast(dict[str, object], raw)
        start, end = spell.get("start"), spell.get("end")
        facts.append(
            DatedFact(
                fact_id=str(spell["fact_id"]),
                subject=str(spell["subject"]),
                relation_label=stored_type.lower(),
                value=str(spell["value"]),
                start=start if isinstance(start, int) else None,
                end=end if isinstance(end, int) else None,
                ongoing=spell.get("ongoing") is True,
                source_paragraph_id=str(spell["source_paragraph"]),
                source_sentence=str(spell["sentence"]),
            )
        )
    return facts
