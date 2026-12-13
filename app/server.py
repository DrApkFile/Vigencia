"""Vigencia's site: browse dated timelines stored in HydraDB, ask "who or what, and when", add a person.

Every answer is read from HydraDB by the same code the benchmark scores (G1): no model writes the answer.
"""

import asyncio
import json
import os
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import Final

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field, TypeAdapter
from selfgraph import SelfGraph

from app.live import LiveModel, LiveUnavailable, wikipedia_text
from vigencia.graph import PageTimeline, name_key
from vigencia.question_parse import ParsedQuestion, TimeWindow, only_template_parse
from vigencia.relations import RELATION_KINDS
from vigencia.store import open_graph, page_entity_id, read_subject_facts, resolve_subject, store_timelines
from vigencia.timeline import ChosenFact, DatedFact, ReadPolicy, facts_in_window
from vigencia.timeparse import describe_month

HERE: Final = Path(__file__).resolve().parent
SNAPSHOT: Final = HERE / "data" / "snapshot.json"
NAMESPACE: Final = os.environ.get("VIGENCIA_SITE_NAMESPACE", "vigencia-site")
POLICY: Final = ReadPolicy()  # the read policy the benchmark scores
RELATION_MEANINGS: Final = {kind.label: kind.meaning for kind in RELATION_KINDS}
NOT_ON_RECORD_REASONS: Final = {
    "question_not_read": "I couldn't read who the question is about, what it asks, or when.",
    "subject_not_found": "Nobody by that name is on record here.",
    "subject_ambiguous": "More than one person on record has that name.",
    "no_fact_for_relation": "This person has nothing on record for that kind of question.",
    "no_fact_in_window": "This person has facts of that kind, but none covers that time.",
}


@dataclass
class Person:
    link: str
    title: str
    names: list[str]
    added: bool = False


@dataclass
class SiteState:
    graph: SelfGraph | None = None
    people: dict[str, Person] = field(default_factory=lambda: dict[str, Person]())
    benchmark: dict[str, list[dict[str, object]]] = field(default_factory=lambda: dict[str, list[dict[str, object]]]())
    results: dict[str, object] = field(default_factory=lambda: dict[str, object]())
    live: LiveModel = field(default_factory=LiveModel)
    write_lock: asyncio.Lock = field(default_factory=asyncio.Lock)


STATE = SiteState()


class SnapshotPage(BaseModel):
    link: str
    title: str
    names: list[str]
    facts: list[DatedFact]


SNAPSHOT_PAGES: Final = TypeAdapter(list[SnapshotPage])


def timelines_from_snapshot(snapshot: dict[str, object]) -> list[PageTimeline]:
    """The snapshot's pages, checked against their types as they are read."""
    return [
        PageTimeline(page.link, page.title, set(page.names), list(page.facts))
        for page in SNAPSHOT_PAGES.validate_python(snapshot["pages"])
    ]


@asynccontextmanager
async def lifespan(_: FastAPI) -> AsyncIterator[None]:
    snapshot = json.loads(SNAPSHOT.read_text(encoding="utf-8"))
    timelines = timelines_from_snapshot(snapshot)
    STATE.benchmark = snapshot.get("benchmark", {})
    STATE.results = snapshot.get("results", {})
    async with open_graph(NAMESPACE) as graph:
        await store_timelines(graph, timelines)
        STATE.graph = graph
        for timeline in timelines:
            if timeline.subject_facts():
                STATE.people[timeline.link] = Person(timeline.link, timeline.title, sorted(timeline.names))
        yield


app = FastAPI(title="Vigencia", lifespan=lifespan)
app.mount("/static", StaticFiles(directory=HERE / "static"), name="static")


def graph() -> SelfGraph:
    if STATE.graph is None:
        raise HTTPException(503, "The graph is still loading.")
    return STATE.graph


def month_text(index: int | None) -> str | None:
    return describe_month(index) if index is not None else None


def fact_view(fact: DatedFact) -> dict[str, object]:
    return {
        "relation": fact.relation_label,
        "value": fact.value,
        "start": fact.start,
        "end": fact.end,
        "start_text": month_text(fact.start),
        "end_text": month_text(fact.end),
        "ongoing": fact.ongoing,
        "sentence": fact.source_sentence,
        "paragraph": fact.source_paragraph_id,
    }


def window_text(window: TimeWindow) -> str:
    first, last = describe_month(window.span.first), describe_month(window.span.last)
    if window.relation == "between":
        return f"between {first} and {last}"
    return f"{window.relation} {first}" if first == last else f"{window.relation} {first} to {last}"


@app.get("/")
async def index() -> FileResponse:
    return FileResponse(HERE / "static" / "index.html")


@app.get("/api/status")
async def status() -> dict[str, object]:
    return {
        "people": len(STATE.people),
        "live_model": STATE.live.on,
        "results": STATE.results,
        "relations": RELATION_MEANINGS,
    }


@app.get("/api/people")
async def people(q: str = "", limit: int = 30) -> list[dict[str, object]]:
    wanted = name_key(q)
    found = [
        person
        for person in STATE.people.values()
        if not wanted or any(wanted in name for name in person.names) or wanted in name_key(person.title)
    ]
    found.sort(key=lambda person: (not person.added, person.title))
    return [
        {"link": p.link, "title": p.title, "added": p.added, "questions": len(STATE.benchmark.get(p.link, []))}
        for p in found[: max(1, min(limit, 100))]
    ]


@app.get("/api/person")
async def person(link: str) -> dict[str, object]:
    found = STATE.people.get(link)
    if found is None:
        raise HTTPException(404, "Nobody with that link is on record here.")
    facts = await read_subject_facts(graph(), page_entity_id(link))
    facts.sort(key=lambda fact: (fact.relation_label, fact.start if fact.start is not None else 10**9, fact.fact_id))
    return {
        "link": link,
        "title": found.title,
        "added": found.added,
        "facts": [fact_view(fact) for fact in facts],
        "benchmark": STATE.benchmark.get(link, []),
    }


class AskBody(BaseModel):
    question: str = Field(min_length=3, max_length=400)
    person: str | None = None


def with_person_named(question: str, person: Person | None) -> str:
    """When a person is open and the question doesn't name them, say who it is about."""
    if person is None or any(name in name_key(question) for name in person.names):
        return question
    return f"About {person.title}: {question}"


async def read_question(question: str) -> tuple[ParsedQuestion | None, str]:
    template = only_template_parse(question)
    if template is not None:
        return template, "template"
    try:
        parsed = await asyncio.to_thread(STATE.live.parse, question)
    except LiveUnavailable as refusal:
        raise HTTPException(503, str(refusal)) from refusal
    return parsed, "model"


def chosen_view(chosen: ChosenFact, window: TimeWindow) -> dict[str, object]:
    view = fact_view(chosen.fact)
    view["ended_before_window"] = chosen.span.last < window.span.first
    return view


@app.post("/api/ask")
async def ask(body: AskBody) -> dict[str, object]:
    open_person = STATE.people.get(body.person) if body.person else None
    question = with_person_named(body.question.strip(), open_person)
    parsed, read_by = await read_question(question)
    if parsed is None:
        return {"status": "not_on_record", "reason": NOT_ON_RECORD_REASONS["question_not_read"], "read_by": read_by}
    reading = {
        "subject": parsed.subject,
        "relation": parsed.relation_label,
        "relation_meaning": RELATION_MEANINGS.get(parsed.relation_label, ""),
        "when": window_text(parsed.window),
        "window_first": parsed.window.span.first,
        "window_last": parsed.window.span.last,
        "read_by": read_by,
    }
    entity = await resolve_subject(graph(), parsed.subject)
    if not entity.startswith("subject:"):
        return {"status": "not_on_record", "reason": NOT_ON_RECORD_REASONS[entity], "reading": reading}
    everything = await read_subject_facts(graph(), entity)
    facts = [fact for fact in everything if fact.relation_label == parsed.relation_label]
    in_window = facts_in_window(facts, parsed.window, POLICY)
    timeline = sorted((fact_view(f) for f in facts), key=lambda view: view["start"] or 0)  # type: ignore[arg-type,return-value]
    person_link = next((p.link for p in STATE.people.values() if page_entity_id(p.link) == entity), None)
    if not in_window:
        reason = "no_fact_in_window" if facts else "no_fact_for_relation"
        return {
            "status": "not_on_record",
            "reason": NOT_ON_RECORD_REASONS[reason],
            "reading": reading,
            "timeline": timeline,
            "person": person_link,
        }
    return {
        "status": "answered",
        "answer": chosen_view(in_window[0], parsed.window),
        "also_in_window": [chosen_view(chosen, parsed.window) for chosen in in_window[1:3]],
        "reading": reading,
        "timeline": timeline,
        "person": person_link,
    }


class AddBody(BaseModel):
    title: str = Field(default="", max_length=120)
    text: str = Field(default="", max_length=40_000)
    wikipedia: str = Field(default="", max_length=300)


@app.post("/api/add")
async def add(body: AddBody, request: Request) -> dict[str, object]:
    visitor = request.headers.get("x-forwarded-for", request.client.host if request.client else "unknown").split(",")[0]
    if not STATE.live.on:
        raise HTTPException(503, "Adding people needs the live model, which is off on this copy of the site.")
    if not STATE.live.adds.allow(visitor):
        raise HTTPException(429, "You can add three people an hour. Try again later.")
    try:
        if body.wikipedia.strip():
            title, text = await asyncio.to_thread(wikipedia_text, body.wikipedia)
        else:
            title, text = body.title.strip(), body.text
            if not title or len(text.strip()) < 200:
                raise LiveUnavailable("Give a name and at least a paragraph of text about them.")
        timeline, tally = await asyncio.to_thread(STATE.live.read_page, title, text)
    except LiveUnavailable as refusal:
        raise HTTPException(503, str(refusal)) from refusal
    if not timeline.subject_facts():
        return {
            "added": False,
            "reason": "No dated facts about this person survived the checks.",
            "dropped": dict(tally.dropped),
        }
    async with STATE.write_lock:
        await store_timelines(graph(), [timeline])
        STATE.people[timeline.link] = Person(timeline.link, timeline.title, sorted(timeline.names), added=True)
    return {"added": True, "link": timeline.link, "facts": tally.facts_kept, "dropped": dict(tally.dropped)}


@app.exception_handler(HTTPException)
async def plain_error(_: Request, error: HTTPException) -> JSONResponse:
    return JSONResponse({"error": error.detail}, status_code=error.status_code)
