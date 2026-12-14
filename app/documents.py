"""Paste any document and SelfGraph reads it into a dated graph, then answers "what was true when" about it.

Everything here runs on SelfGraph's own features, each document in its own namespace:
- insert.text with SelfGraph's extraction prompts and a small schema, called through the site's model;
- valid time: a fact holds from its start year, and a stated end year retires it (vigencia.native_store);
- known_at: read the document as it stood before a later update was pasted;
- conflicts: the schema caps some relations (one chair per board at a time), and retrieval reports an endpoint
  that holds more than its cap in a year, so two sources that disagree are shown side by side;
- neighbors and find_path: who is linked to whom, in a chosen year;
- retrieve, check_answerable and check_citations: a question is answered from numbered records, and SelfGraph
  checks that the answer cites one of them.
Documents live until the site restarts.
"""

import asyncio
import hashlib
import re
import uuid
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from datetime import UTC, date, datetime
from typing import Final, cast

from fastapi import APIRouter, HTTPException, Request
from pydantic import BaseModel, Field
from selfgraph import HydraDBStore, Relation, SelfGraph, neighbors_mermaid
from selfgraph.errors import ExtractionError, NotFoundError, ValidationError
from selfgraph.llm.tasks import LLMTasks
from selfgraph.protocols import LLMClient

from app.live import LiveModel, LiveUnavailable
from vigencia.llm.requests import Decoding, LlmRequest
from vigencia.native_store import end_relations
from vigencia.selfgraph_model import SelfGraphModel
from vigencia.store import BOLT_URL, TOKEN_FILE

MAX_DOCUMENT_CHARS: Final = 6_000
MAX_DOCUMENTS: Final = 200
DOCUMENT_SCHEMA: Final = {
    "relations": [
        {"type": "WORKED_AT", "aliases": ["EMPLOYED_BY", "WORKS_AT"]},
        {"type": "HELD_POSITION", "aliases": ["SERVED_AS", "HOLDS_POSITION"]},
        {
            "type": "CHAIRED",
            "aliases": ["CHAIRS", "CHAIR_OF", "CHAIRS_BOARD_OF", "CHAIRED_BOARD_OF"],
            "to": {"max_count": 1},
        },
        {"type": "LED", "aliases": ["CEO_OF", "HEAD_OF", "DIRECTED", "LEADS"], "to": {"max_count": 1}},
        {"type": "MARRIED_TO", "aliases": ["SPOUSE_OF"], "from": {"max_count": 1}},
        {"type": "PLAYED_FOR", "aliases": ["PLAYS_FOR"], "from": {"max_count": 1}},
        {"type": "MEMBER_OF"},
        {"type": "STUDIED_AT"},
        {"type": "LIVED_IN"},
        {"type": "OWNED", "aliases": ["OWNS"]},
    ]
}
RELATION_GUIDANCE: Final = (
    "Use short UPPER_SNAKE verb types such as WORKED_AT, HELD_POSITION, CHAIRED, LED, MEMBER_OF, PLAYED_FOR, "
    "LIVED_IN, MARRIED_TO, STUDIED_AT, OWNED. For a state that holds over a period, set event_time to when it "
    "began and add the properties start and end as years written in the text; leave end out when the text says "
    "it continues or gives no end. When the text says a state ended (left, resigned, stepped down, lost), still "
    "output that relation, with the same type and target as when it held, and its end year; give a start only if "
    "the text states when it began. Always set event_time when the text gives a start year. Point a "
    "relation at the organisation itself, not at a part of it such as its board. Use only dates the text states."
)
ENTITY_GUIDANCE: Final = (
    "Name an organisation by its own name, without words such as 'the board of', so every mention of it is one entity."
)
ORGANISATION_TYPES: Final = frozenset(
    {
        "organization",
        "organisation",
        "company",
        "corporation",
        "firm",
        "business",
        "institution",
        "foundation",
        "nonprofit",
        "non-profit",
        "charity",
        "agency",
        "ngo",
        "bank",
    }
)
BOARD_PREFIX: Final = re.compile(r"^(?:the\s+)?board(?:\s+of\s+directors)?\s+of\s+(?:the\s+)?", re.IGNORECASE)
CHAIR_PREFIX: Final = re.compile(
    r"^(?:the\s+)?(?:chair|chairman|chairwoman|chairperson)\s+of\s+(?:the\s+)?", re.IGNORECASE
)


def organisation_name(name: str) -> str:
    """One name per organisation: "the board of Zenith Health" and "Zenith Health" are the same entity, so
    a profile that says she chairs the board and an update that says she left as chair end the same fact."""
    rest = BOARD_PREFIX.sub("", CHAIR_PREFIX.sub("", name.strip()))
    return rest if rest else name


def _is_chair(name: str) -> bool:
    return bool(CHAIR_PREFIX.match(name.strip())) and organisation_name(name) != name


def tidy_entity(entity: dict[str, object]) -> dict[str, object]:
    name = entity.get("name")
    kind = entity.get("type")
    tidied = dict(entity)
    if isinstance(name, str):
        tidied["name"] = organisation_name(name)
        if _is_chair(name) or BOARD_PREFIX.match(name.strip()):
            tidied["type"] = "Organization"
    if isinstance(kind, str) and kind.lower() in ORGANISATION_TYPES:
        tidied["type"] = "Organization"
    aliases = entity.get("aliases")
    if isinstance(aliases, list):
        tidied["aliases"] = [organisation_name(a) if isinstance(a, str) else a for a in cast(list[object], aliases)]
    return tidied


def tidy_relation(relation: dict[str, object]) -> dict[str, object]:
    tidied = dict(relation)
    target = relation.get("to_entity")
    if isinstance(target, str):
        tidied["to_entity"] = organisation_name(target)
        if _is_chair(target):
            tidied["type"] = "CHAIRED"  # "held the position chair of X" is chairing X
    properties = relation.get("properties")
    if isinstance(properties, dict):
        props = cast(dict[str, object], properties)
        start, end = stated_year(props.get("start")), stated_year(props.get("end"))
        if end is not None and start == end:
            # "stepped down in 2023" states an end, not a one-year spell: keep the end, so the stored relation
            # from an earlier document is the one that ends, with its own start
            tidied["properties"] = {k: v for k, v in props.items() if k != "start"}
            tidied["event_time"] = None
    return tidied


def tidy_extraction(data: object) -> object:
    """SelfGraph's extraction output with organisations named and typed one way, read before SelfGraph stores it."""
    if not isinstance(data, dict):
        return data
    tidied = dict(cast(dict[str, object], data))
    entities = tidied.get("entities")
    if isinstance(entities, list):
        tidied["entities"] = [
            tidy_entity(cast(dict[str, object], e)) if isinstance(e, dict) else e for e in cast(list[object], entities)
        ]
    relations = tidied.get("relations")
    if isinstance(relations, list):
        tidied["relations"] = [
            tidy_relation(cast(dict[str, object], r)) if isinstance(r, dict) else r
            for r in cast(list[object], relations)
        ]
    return tidied


ONLY_FACT_PASSES: Final = {"preferences": {"enabled": False}, "decisions": {"enabled": False}}
ANSWER_DECODING: Final = Decoding(max_output_tokens=200)


@dataclass
class DocumentSource:
    source_id: str
    title: str
    added_at: datetime


@dataclass
class Document:
    id: str
    namespace: str
    title: str
    sources: list[DocumentSource] = field(default_factory=lambda: list[DocumentSource]())
    models: set[str] = field(default_factory=lambda: set[str]())


@dataclass
class Documents:
    live: LiveModel
    by_id: dict[str, Document] = field(default_factory=lambda: dict[str, Document]())
    lock: asyncio.Lock = field(default_factory=asyncio.Lock)


def year_start(year: int) -> datetime:
    return datetime(year, 1, 1, tzinfo=UTC)


def stated_year(value: object) -> int | None:
    text = str(value or "").strip()
    return int(text) if text.isdigit() and 1 <= int(text) <= 9998 else None


@asynccontextmanager
async def document_graph(namespace: str, model: SelfGraphModel | None = None) -> AsyncIterator[SelfGraph]:
    graph = SelfGraph(
        store=HydraDBStore(BOLT_URL, auth=TOKEN_FILE.read_text(encoding="utf-8").strip()),
        namespace=namespace,
        llm=cast("LLMClient | None", model),
        llm_tasks=cast(LLMTasks, ONLY_FACT_PASSES) if model is not None else None,
        instructions={"relations": RELATION_GUIDANCE, "entities": ENTITY_GUIDANCE},
        schema=DOCUMENT_SCHEMA,
        contradiction="warn",
        redact=False,
    )
    async with graph:
        yield graph


async def end_stated(graph: SelfGraph, relations: list[Relation]) -> int:
    """Retire, at the end of its stated end year, each relation the text says ended; SelfGraph has no call for it."""
    ended = 0
    for relation in relations:
        year = stated_year(relation.properties.get("end"))
        if year is None or relation.invalidated_at is not None:
            continue
        try:
            await end_relations(graph, [(relation.id, datetime(year, 12, 31, tzinfo=UTC))])
        except ValidationError:
            continue  # already ended by an earlier paste
        ended += 1
    return ended


def ends_only(relation: Relation) -> int | None:
    """The year a relation says something stopped, when it states an end and no start ("stepped down in 2023")."""
    if relation.event_time is not None or stated_year(relation.properties.get("start")) is not None:
        return None
    return stated_year(relation.properties.get("end"))


def earlier_to_end(ending: Relation, candidates: list[Relation]) -> list[str]:
    """The open facts between the same two entities that an end-only fact closes, whatever verb each was read
    with: one model reads "chairs the board of Zenith Health" as chaired, another reads "stepped down as chair
    of Zenith Health" as held position, and both are the same spell."""
    year = ends_only(ending)
    if year is None:
        return []
    return [
        candidate.id
        for candidate in candidates
        if candidate.id != ending.id
        and candidate.from_entity == ending.from_entity
        and candidate.to_entity == ending.to_entity
        and candidate.invalidated_at is None
        and (candidate.event_time is None or candidate.event_time.year <= year)
    ]


async def end_earlier(graph: SelfGraph, relations: list[Relation]) -> int:
    """End, at the stated year, the earlier open facts that an end-only fact in this paste closes."""
    ended = 0
    for relation in relations:
        year = ends_only(relation)
        if year is None:
            continue
        candidates = (
            await graph.relations.list(from_entity=relation.from_entity, to_entity=relation.to_entity, limit=50)
        ).items
        for relation_id in earlier_to_end(relation, list(candidates)):
            try:
                await end_relations(graph, [(relation_id, datetime(year, 12, 31, tzinfo=UTC))])
            except ValidationError:
                continue
            ended += 1
    return ended


async def date_stated(graph: SelfGraph, relations: list[Relation], source_id: str) -> list[Relation]:
    """Give a relation the start year its own properties state when the model left event_time empty."""
    undated = [r for r in relations if r.event_time is None and stated_year(r.properties.get("start")) is not None]
    if not undated:
        return relations
    restated = await graph.insert.facts(
        {
            "relations": [
                {
                    "from_entity": r.from_entity,
                    "type": r.type,
                    "to_entity": r.to_entity,
                    "event_time": f"{stated_year(r.properties.get('start')):04d}-01-01",
                    "properties": r.properties,
                }
                for r in undated
            ]
        },
        source_id=source_id,
    )
    again = {r.id: r for r in restated.relations}
    return [again.get(r.id, r) for r in relations]


async def read_into(documents: Documents, document: Document, title: str, text: str) -> dict[str, object]:
    model = SelfGraphModel(documents.live.complete, tidy_extraction)
    source = DocumentSource(f"doc:{document.id}:{len(document.sources) + 1}", title, datetime.now(UTC))
    async with document_graph(document.namespace, model) as graph:
        result = await graph.insert.text(text, source_id=source.source_id, metadata={"title": title})
        relations = await date_stated(graph, list(result.relations), source.source_id)
        ended = await end_stated(graph, relations)
        ended += await end_earlier(graph, relations)
    document.sources.append(source)
    document.models |= model.models
    return {
        "relations": len(relations),
        "ended": ended,
        "warnings": [warning.message for warning in result.warnings][:6],
    }


async def names_of(graph: SelfGraph) -> dict[str, str]:
    page = await graph.entities.list(limit=500)
    return {entity.id: entity.name for entity in page.items}


def fact_line(relation: Relation, names: dict[str, str]) -> dict[str, object]:
    start = stated_year(relation.properties.get("start")) or (
        relation.event_time.year if relation.event_time is not None else None
    )
    return {
        "id": relation.id,
        "subject": names.get(relation.from_entity, relation.from_entity),
        "relation": relation.type.lower().replace("_", " "),
        "object": names.get(relation.to_entity, relation.to_entity),
        "start": start,
        "end": stated_year(relation.properties.get("end")),
        "ongoing": relation.invalidated_at is None,
    }


async def evidence_of(graph: SelfGraph, relation_id: str) -> tuple[str, set[str]]:
    """The relation's first quote, and every source that backs it."""
    page = await graph.relations.evidence(relation_id, limit=20)
    quote = next((item.quote for item in page.items if item.quote), "")
    return quote, {item.source_id for item in page.items}


def newest_source(document: Document, source_ids: set[str], known_at: datetime | None) -> str:
    """The title of the latest source behind a fact, among those pasted before known_at when it is given."""
    titles = [
        source.title
        for source in document.sources
        if source.source_id in source_ids and (known_at is None or source.added_at < known_at)
    ]
    return titles[-1] if titles else ""


def known_cut(document: Document, before_source: int | None) -> datetime | None:
    """The moment just before a source was pasted, to read the document as it stood then."""
    if before_source is None or not 1 < before_source <= len(document.sources):
        return None
    return document.sources[before_source - 1].added_at


async def document_view(document: Document, year: int | None, before_source: int | None) -> dict[str, object]:
    """Every fact with its quote, what held in one year (as known now, or before a later paste), and conflicts."""
    known_at = known_cut(document, before_source)
    async with document_graph(document.namespace) as graph:
        names = await names_of(graph)
        everything = (await graph.relations.list(include_invalidated=True, limit=500)).items
        facts: list[dict[str, object]] = []
        backing: dict[str, set[str]] = {}
        for relation in everything:
            line = fact_line(relation, names)
            line["quote"], backing[relation.id] = await evidence_of(graph, relation.id)
            line["source"] = newest_source(document, backing[relation.id], None)
            facts.append(line)
        facts.sort(key=lambda line: (str(line["subject"]), cast(int, line["start"] or 0), str(line["relation"])))
        years = sorted({y for line in facts for y in (line["start"], line["end"]) if isinstance(y, int)})
        chosen = year if year is not None else (years[-1] if years else date.today().year)
        entity_ids = sorted({r.from_entity for r in everything} | {r.to_entity for r in everything})
        held: list[dict[str, object]] = []
        conflicts: list[dict[str, object]] = []
        if entity_ids:
            at = datetime(chosen, 7, 1, tzinfo=UTC)
            retrieved = await graph.retrieve(
                entity_ids=entity_ids[:60], depth=1, as_of=at, known_at=known_at, max_nodes=200, budget_tokens=1500
            )
            by_id = {relation.id: relation for relation in everything}
            # As known now, a fact shows its newest version (with any end learned later); before a paste, the
            # version SelfGraph returned for that moment, credited to a source that existed then.
            held = sorted(
                (
                    {
                        **fact_line(relation if known_at is not None else by_id.get(relation.id, relation), names),
                        "source": newest_source(document, backing.get(relation.id, set()), known_at),
                    }
                    for relation in retrieved.subgraph.relations
                ),
                key=lambda line: (str(line["subject"]), str(line["relation"])),
            )
            conflicts = [
                {
                    "where": names.get(conflict.endpoint, conflict.endpoint),
                    "relation": conflict.type.lower().replace("_", " "),
                    "facts": [
                        {
                            **fact_line(by_id[rid], names),
                            "source": newest_source(document, backing.get(rid, set()), None),
                        }
                        for rid in conflict.relations
                        if rid in by_id
                    ],
                }
                for conflict in retrieved.conflicts
            ]
        subjects = sorted({r.from_entity for r in everything})
    return {
        "id": document.id,
        "title": document.title,
        "sources": [
            {"n": n, "title": source.title, "added": source.added_at.isoformat(timespec="seconds")}
            for n, source in enumerate(document.sources, start=1)
        ],
        "models": sorted(document.models),
        "facts": facts,
        "years": years,
        "year": chosen,
        "known_before": before_source if known_at is not None else None,
        "held": held,
        "conflicts": conflicts,
        "entities": [{"id": eid, "name": names.get(eid, eid)} for eid in entity_ids],
        "subjects": [{"id": eid, "name": names.get(eid, eid)} for eid in subjects],
    }


async def connections_view(document: Document, entity: str, other: str | None, year: int) -> dict[str, object]:
    """Who the entity was linked to in a year, and the shortest path to a second entity, from SelfGraph's walks."""
    at = datetime(year, 7, 1, tzinfo=UTC)
    async with document_graph(document.namespace) as graph:
        try:
            around = await graph.neighbors(entity, depth=2, as_of=at, limit=40)
            path = await graph.find_path(entity, other, as_of=at) if other else None
        except NotFoundError as missing:
            raise HTTPException(404, "That name isn't in this document's graph.") from missing
    steps = []
    if path is not None and path.found:
        steps = [
            {"relation": step.relation.type.lower().replace("_", " "), "to": step.entity.name} for step in path.steps
        ]
    return {
        "year": year,
        "mermaid": neighbors_mermaid(path if path is not None and path.found else around),
        "path": None if path is None else {"found": path.found, "from": path.start.name, "steps": steps},
        "linked": sorted({n.entity.name for n in around.neighbors}),
    }


def answer_prompt(question: str, records: str) -> str:
    return (
        "Answer the question from the numbered records only. Give a short answer and cite the record numbers you "
        "used in square brackets, like [2]. If the records don't answer it, reply exactly: Not on record.\n\n"
        f"Records:\n{records}\n\nQuestion: {question}\nAnswer:"
    )


async def ask_view(documents: Documents, document: Document, question: str, year: int | None) -> dict[str, object]:
    """Answer from SelfGraph's numbered retrieval, after its answerable check, and check the answer's citations."""
    as_of = datetime(year, 7, 1, tzinfo=UTC) if year is not None else None
    async with document_graph(document.namespace) as graph:
        report = await graph.check_answerable(question, as_of=as_of)
        result = await graph.retrieve(question, as_of=as_of, numbered=True, budget_tokens=1200)
        records = result.evidence or []
        listing = "\n".join(f"[{item.n}] {item.text}" for item in records)
        answer = "Not on record."
        if records and report.verdict != "not_answerable":
            request = LlmRequest(
                kind="answer",
                label=f"doc-ask|{document.id}|{hashlib.sha256(question.encode()).hexdigest()[:12]}",
                prompt=answer_prompt(question, listing),
                decoding=ANSWER_DECODING,
            )
            reply = await asyncio.to_thread(documents.live.complete, request)
            if not reply.ok:
                raise HTTPException(503, "The live model is busy. Try again in a minute.")
            answer = reply.text.strip() or "Not on record."
        citations = await graph.check_citations(answer, result) if answer != "Not on record." else None
    return {
        "question": question,
        "year": year,
        "answer": answer,
        "answerable": {"verdict": report.verdict, "missing": report.missing},
        "records": [{"n": item.n, "kind": item.kind, "text": item.text} for item in records[:12]],
        "citations": None
        if citations is None
        else {"ok": citations.ok, "unknown": citations.unknown, "uncited": citations.uncited[:3]},
        "conflicts": len(result.conflicts),
    }


class PasteBody(BaseModel):
    title: str = Field(min_length=1, max_length=120)
    text: str = Field(min_length=40, max_length=MAX_DOCUMENT_CHARS)


class AskDocumentBody(BaseModel):
    question: str = Field(min_length=3, max_length=300)
    year: int | None = Field(default=None, ge=1, le=9998)


def visitor_of(request: Request) -> str:
    forwarded = request.headers.get("x-forwarded-for", "")
    return (forwarded or (request.client.host if request.client else "unknown")).split(",")[0].strip()


def router(documents: Documents) -> APIRouter:
    api = APIRouter(prefix="/api/documents")

    def found(document_id: str) -> Document:
        document = documents.by_id.get(document_id)
        if document is None:
            raise HTTPException(404, "That document isn't here. Documents last until the site restarts.")
        return document

    def admit(request: Request) -> None:
        if not documents.live.on:
            raise HTTPException(503, "Reading documents needs the live model, which is off on this copy of the site.")
        if not documents.live.documents.allow(visitor_of(request)):
            raise HTTPException(429, "You can paste six documents or updates an hour. Try again later.")

    async def read(document: Document, body: PasteBody) -> dict[str, object]:
        async with documents.lock:
            try:
                tally = await read_into(documents, document, body.title.strip(), body.text)
            except LiveUnavailable as refusal:
                raise HTTPException(503, str(refusal)) from refusal
            except ExtractionError as busy:
                raise HTTPException(
                    503, "The live model is busy and couldn't read the text. Try again in a minute."
                ) from busy
        view = await document_view(document, None, None)
        view["read"] = tally
        return view

    @api.post("")
    async def paste(body: PasteBody, request: Request) -> dict[str, object]:  # pyright: ignore[reportUnusedFunction]
        admit(request)
        if len(documents.by_id) >= MAX_DOCUMENTS:
            raise HTTPException(503, "This copy of the site holds as many documents as it can. Try again later.")
        document_id = uuid.uuid4().hex[:12]
        document = Document(document_id, f"doc-{document_id}", body.title.strip())
        documents.by_id[document_id] = document
        try:
            return await read(document, body)
        except HTTPException:
            documents.by_id.pop(document_id, None)
            raise

    @api.post("/{document_id}/update")
    async def update(document_id: str, body: PasteBody, request: Request) -> dict[str, object]:  # pyright: ignore[reportUnusedFunction]
        document = found(document_id)
        admit(request)
        return await read(document, body)

    @api.get("/{document_id}")
    async def view(document_id: str, year: int | None = None, before: int | None = None) -> dict[str, object]:  # pyright: ignore[reportUnusedFunction]
        if year is not None and not 1 <= year <= 9998:
            raise HTTPException(422, "Give a year between 1 and 9998.")
        return await document_view(found(document_id), year, before)

    @api.get("/{document_id}/connections")
    async def connections(document_id: str, entity: str, year: int, other: str | None = None) -> dict[str, object]:  # pyright: ignore[reportUnusedFunction]
        if not 1 <= year <= 9998:
            raise HTTPException(422, "Give a year between 1 and 9998.")
        return await connections_view(found(document_id), entity, other or None, year)

    @api.post("/{document_id}/ask")
    async def ask(document_id: str, body: AskDocumentBody, request: Request) -> dict[str, object]:  # pyright: ignore[reportUnusedFunction]
        document = found(document_id)
        if not documents.live.on:
            raise HTTPException(503, "Asking needs the live model, which is off on this copy of the site.")
        if not documents.live.questions.allow(visitor_of(request)):
            raise HTTPException(429, "You can ask twenty questions an hour about documents. Try again later.")
        return await ask_view(documents, document, body.question.strip(), body.year)

    return api
