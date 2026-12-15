"""Vigencia's site: browse dated timelines stored in HydraDB, ask "who or what, and when", add a person.

Every fact's dates live in SelfGraph's own valid time (vigencia.native_store): an answer is a SelfGraph range read
of the question's window, ranked by the rules the benchmark scores. SelfGraph also checks the question is answerable,
returns the cited path behind each answer, says what changed between two dates, and records pasted text as a
source. No model writes the answer. Pasted documents (app.documents) are read by SelfGraph's own extraction.
"""

import asyncio
import hashlib
import json
import os
from collections.abc import AsyncIterator, Iterable
from contextlib import AsyncExitStack, asynccontextmanager, suppress
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Final

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import HTMLResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field, TypeAdapter
from selfgraph import SelfGraph, neighbors_mermaid

from app.documents import Documents
from app.documents import router as documents_router
from app.live import LiveModel, LiveUnavailable, wikipedia_text
from vigencia.graph import PageTimeline, name_key
from vigencia.native_store import all_spells, facts_as_of, month_date, read_window, store_timelines_native
from vigencia.question_parse import ParsedQuestion, TimeWindow, only_template_parse
from vigencia.relations import RELATION_KINDS
from vigencia.store import BOLT_URL, open_graph, page_entity_id, relation_type, resolve_subject
from vigencia.timeline import ChosenFact, DatedFact, ReadPolicy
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
    load_error: str | None = None

    @property
    def ready(self) -> bool:
        return self.graph is not None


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


GRAPH_WAIT_SECONDS: Final = 120.0


async def wait_for_graph_port(seconds: float = GRAPH_WAIT_SECONDS) -> None:
    """Wait until the local HydraDB node takes connections, since start.sh starts it beside the web server."""
    host_port = BOLT_URL.removeprefix("bolt://")
    host, port = host_port.rsplit(":", 1)
    deadline = asyncio.get_running_loop().time() + seconds
    while True:
        try:
            _, writer = await asyncio.open_connection(host, int(port))
        except OSError:
            if asyncio.get_running_loop().time() > deadline:
                raise TimeoutError(f"HydraDB did not open {host_port} within {seconds:.0f} seconds") from None
            await asyncio.sleep(0.5)
            continue
        writer.close()
        with suppress(OSError):
            await writer.wait_closed()
        return


async def load_graph(stack: AsyncExitStack, timelines: list[PageTimeline]) -> None:
    """Store the snapshot's timelines in SelfGraph, then open the site's answers."""
    try:
        await wait_for_graph_port()
        graph = await stack.enter_async_context(open_graph(NAMESPACE))
        await store_timelines_native(graph, timelines, POLICY)
        people = {
            timeline.link: Person(timeline.link, timeline.title, sorted(timeline.names))
            for timeline in timelines
            if timeline.subject_facts()
        }
        STATE.people.update(people)
        STATE.graph = graph
    except Exception as error:  # shown on the waking page and in /api/status instead of a silent hang
        STATE.load_error = f"{type(error).__name__}: {error}"
        raise


@asynccontextmanager
async def lifespan(_: FastAPI) -> AsyncIterator[None]:
    """Serve at once, and load the graph in the background, so a visit that wakes the site gets a page."""
    snapshot = json.loads(SNAPSHOT.read_text(encoding="utf-8"))
    timelines = timelines_from_snapshot(snapshot)
    STATE.benchmark = snapshot.get("benchmark", {})
    STATE.results = snapshot.get("results", {})
    async with AsyncExitStack() as stack:
        loading = asyncio.create_task(load_graph(stack, timelines))
        try:
            yield
        finally:
            loading.cancel()
            with suppress(asyncio.CancelledError, Exception):
                await loading


app = FastAPI(title="Vigencia", lifespan=lifespan)
app.mount("/static", StaticFiles(directory=HERE / "static"), name="static")
app.include_router(documents_router(Documents(STATE.live)))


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


def asset_version(name: str) -> str:
    return hashlib.sha256((HERE / "static" / name).read_bytes()).hexdigest()[:12]


def index_page() -> str:
    """The page, with each script and style sheet named by its content, so a browser never runs an old copy."""
    page = (HERE / "static" / "index.html").read_text(encoding="utf-8")
    for name in ("site.css", "site.js"):
        page = page.replace(f'/static/{name}"', f'/static/{name}?v={asset_version(name)}"')
    return page


INDEX_PAGE: Final = index_page()


WAKING_PAGE: Final = (HERE / "static" / "waking.html").read_text(encoding="utf-8")


@app.get("/")
async def index() -> HTMLResponse:
    if not STATE.ready:
        return HTMLResponse(WAKING_PAGE, headers={"Cache-Control": "no-store"})
    return HTMLResponse(INDEX_PAGE, headers={"Cache-Control": "no-cache"})


@app.get("/api/status", response_model=None)
async def status() -> dict[str, object] | JSONResponse:
    if not STATE.ready:  # Railway's deploy check and the waking page both wait on this
        return JSONResponse(
            {"ready": False, "load_error": STATE.load_error},
            status_code=503,
            headers={"Retry-After": "2", "Cache-Control": "no-store"},
        )
    return {
        "ready": True,
        "people": len(STATE.people),
        "live_model": STATE.live.on,
        "live_models": STATE.live.models,
        "live_refusals": STATE.live.last_refusals,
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
    facts = await all_spells(graph(), page_entity_id(link))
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


def with_person_named(question: str, person: Person | None, people: Iterable[Person] = ()) -> str:
    """When a person is open and the question names nobody, say who it is about.

    A question that names the open person, anyone else on record, or a subject the templates can read is left as
    typed, so a question about someone else is never sent on as being about the open person.
    """
    if person is None:
        return question
    key = name_key(question)
    if any(name in key for other in (person, *people) for name in other.names):
        return question
    if only_template_parse(question) is not None:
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
    question = with_person_named(body.question.strip(), open_person, STATE.people.values())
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
    check = await answerable(question, parsed.window)
    if not entity.startswith("subject:"):
        return {"status": "not_on_record", "reason": NOT_ON_RECORD_REASONS[entity], "reading": reading, "check": check}
    everything = await all_spells(graph(), entity)
    facts = [fact for fact in everything if fact.relation_label == parsed.relation_label]
    in_window = await read_window(graph(), entity, parsed.relation_label, parsed.window, POLICY)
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
            "check": check,
        }
    return {
        "status": "answered",
        "answer": chosen_view(in_window[0], parsed.window),
        "also_in_window": [chosen_view(chosen, parsed.window) for chosen in in_window[1:3]],
        "reading": reading,
        "timeline": timeline,
        "person": person_link,
        "check": check,
        "sources": await cited_path(entity, parsed.relation_label, parsed.window, in_window[0]),
    }


async def answerable(question: str, window: TimeWindow) -> dict[str, object]:
    """SelfGraph's own check, without a model, of whether the graph held what the question names at that time."""
    report = await graph().check_answerable(question, as_of=month_date(window.span.first).date())
    return {
        "verdict": report.verdict,
        "covered": [term.term for term in report.terms if term.status != "missing"],
        "missing": report.missing,
    }


async def cited_path(entity: str, relation_label: str, window: TimeWindow, chosen: ChosenFact) -> dict[str, object]:
    """SelfGraph's retrieval around the subject in the window, numbered, and its check that the answer cites it."""
    result = await graph().retrieve(
        entity_ids=[entity],
        valid_from=month_date(window.span.first).date(),
        valid_to=month_date(window.span.last + 1).date(),
        depth=1,
        numbered=True,
        budget_tokens=900,
    )
    evidence = result.evidence or []
    wanted = relation_type(relation_label)
    cited = next(
        (
            item.n
            for item in evidence
            if item.kind == "relation" and f"-[{wanted}]->" in item.text and chosen.fact.value in item.text
        ),
        None,
    )
    report = await graph().check_citations(f"{chosen.fact.value} [{cited}].", result) if cited else None
    return {
        "records": [{"n": item.n, "kind": item.kind, "text": item.text} for item in evidence[:12]],
        "cited": cited,
        "citation_ok": report.ok if report is not None else False,
    }


def year_moment(year: int) -> datetime:
    return datetime(year, 1, 1, tzinfo=UTC)


@app.get("/api/changes")
async def changes(link: str, since: int, until: int) -> dict[str, object]:
    """What changed for a person between two years, from SelfGraph's point-in-time and range reads."""
    if link not in STATE.people:
        raise HTTPException(404, "Nobody with that link is on record here.")
    if not 1 <= since < until <= 9998:
        raise HTTPException(422, "Give two years, the first before the second.")
    entity = page_entity_id(link)
    before = {(f.relation_label, f.value): f for f in await facts_as_of(graph(), entity, year_moment(since))}
    after = {(f.relation_label, f.value): f for f in await facts_as_of(graph(), entity, year_moment(until))}
    page = await graph().relations.list(
        from_entity=entity, valid_from=year_moment(since), valid_to=year_moment(until), valid_mode="starts", limit=200
    )
    started_between = {(r.type.lower(), str(r.properties.get("value", ""))) for r in page.items}
    return {
        "since": since,
        "until": until,
        "held_throughout": [fact_view(f) for key, f in sorted(before.items()) if key in after],
        "ended": [fact_view(f) for key, f in sorted(before.items()) if key not in after],
        "started": [fact_view(f) for key, f in sorted(after.items()) if key not in before],
        "came_and_went": [
            {"relation": relation, "value": value}
            for relation, value in sorted(started_between - set(after) - set(before))
        ],
    }


@app.get("/api/connections")
async def connections(link: str, year: int) -> dict[str, object]:
    """The person's graph neighbourhood as it stood in one year, from SelfGraph's neighbours walk."""
    if link not in STATE.people:
        raise HTTPException(404, "Nobody with that link is on record here.")
    result = await graph().neighbors(page_entity_id(link), as_of=year_moment(year).date().replace(month=7), limit=40)
    return {
        "year": year,
        "mermaid": neighbors_mermaid(result),
        "links": [
            {"relation": r.type.lower(), "value": str(r.properties.get("value", r.to_entity))} for r in result.relations
        ],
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
        await graph().insert.text(text, source_id=timeline.link, facts={"entities": [], "relations": []})
        await store_timelines_native(graph(), [timeline], POLICY)
        STATE.people[timeline.link] = Person(timeline.link, timeline.title, sorted(timeline.names), added=True)
    return {"added": True, "link": timeline.link, "facts": tally.facts_kept, "dropped": dict(tally.dropped)}


@app.exception_handler(HTTPException)
async def plain_error(_: Request, error: HTTPException) -> JSONResponse:
    return JSONResponse({"error": error.detail}, status_code=error.status_code)
