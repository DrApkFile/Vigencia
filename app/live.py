"""The two steps the site sends to a model live: reading a free-form question, and reading a new page.

Both use the same prompts and the same checks as the benchmark. The key comes only from the host's secret
settings (GEMINI_API_KEY); without it the site still answers questions in the benchmark's wording. When Google
turns Gemma away as busy, the site tries a second model once, then Groq if the host set GROQ_API_KEY, and every
reply says which model wrote it. Groq is a backup for the live site only; the scored runs never use it.
"""

import os
import re
import time
from collections import deque
from dataclasses import dataclass, field
from typing import Final
from urllib.parse import unquote

import httpx

from vigencia.graph import PAGE_PART_CHARS, PageTimeline, extraction_requests, name_key
from vigencia.llm.gemini import FreeTierLimits, GeminiBackend
from vigencia.llm.groq import GroqBackend
from vigencia.llm.requests import LlmReply, LlmRequest
from vigencia.model_output import ExtractionTally, facts_from_extraction, parsed_question_from_model
from vigencia.prompts import parse_request
from vigencia.question_parse import ParsedQuestion
from vigencia.timeqa import Page, Paragraph

LIVE_MODEL: Final = os.environ.get("VIGENCIA_LIVE_MODEL", "gemma-4-26b-a4b-it")
FALLBACK_MODEL: Final = os.environ.get("VIGENCIA_FALLBACK_MODEL", "gemini-2.5-flash-lite")
GROQ_FIRST: Final = os.environ.get("VIGENCIA_LIVE_FIRST", "").strip().lower() == "groq"
MAX_ADDED_CHARS: Final = 3 * PAGE_PART_CHARS
ADDS_PER_VISITOR_PER_HOUR: Final = 3
DOCUMENTS_PER_VISITOR_PER_HOUR: Final = 6
DOCUMENT_QUESTIONS_PER_VISITOR_PER_HOUR: Final = 20
WIKIPEDIA_LINK: Final = re.compile(r"^https?://en\.(?:m\.)?wikipedia\.org/wiki/(?P<title>[^?#]+)$")
WIKIPEDIA_API: Final = "https://en.wikipedia.org/w/api.php"
SITE_USER_AGENT: Final = "Vigencia/0.1 (open-source demo; https://github.com/DrApkFile/Vigencia)"


class LiveUnavailable(Exception):
    """The live model is switched off, busy, or refused; the message says which, in plain words."""


@dataclass
class VisitorLimit:
    per_hour: int
    seen: dict[str, deque[float]] = field(default_factory=lambda: dict[str, deque[float]]())

    def allow(self, visitor: str) -> bool:
        now = time.monotonic()
        times = self.seen.setdefault(visitor, deque())
        while times and now - times[0] > 3600:
            times.popleft()
        if len(times) >= self.per_hour:
            return False
        times.append(now)
        return True


class LiveModel:
    def __init__(self) -> None:
        key = os.environ.get("GEMINI_API_KEY", "").strip()
        primary = FreeTierLimits(
            requests_per_minute=25, input_tokens_per_minute=12_000, concurrency=2, timeout_seconds=40, attempts=2
        )
        fallback = FreeTierLimits(
            requests_per_minute=10, input_tokens_per_minute=60_000, concurrency=2, timeout_seconds=40, attempts=2
        )
        backends: list[GeminiBackend | GroqBackend] = (
            [GeminiBackend(LIVE_MODEL, key, primary), GeminiBackend(FALLBACK_MODEL, key, fallback)] if key else []
        )
        groq_key = os.environ.get("GROQ_API_KEY", "").strip()
        if groq_key:
            groq = GroqBackend(groq_key)
            backends = [groq, *backends] if GROQ_FIRST else [*backends, groq]
        self.backends = backends
        self.last_refusals: dict[str, str] = {}
        self.adds = VisitorLimit(ADDS_PER_VISITOR_PER_HOUR)
        self.documents = VisitorLimit(DOCUMENTS_PER_VISITOR_PER_HOUR)
        self.questions = VisitorLimit(DOCUMENT_QUESTIONS_PER_VISITOR_PER_HOUR)

    @property
    def on(self) -> bool:
        return bool(self.backends)

    @property
    def models(self) -> list[str]:
        """The models the site tries, in order, by name only."""
        return [backend.model_id.split("@")[0] for backend in self.backends]

    def complete(self, request: LlmRequest) -> LlmReply:
        """The first model that answers, in order; a failed reply when every model refused."""
        if not self.backends:
            raise LiveUnavailable("The live model is off on this copy of the site.")
        reply = self.backends[0].complete(request)
        self._note(reply)
        for backend in self.backends[1:]:
            if reply.ok:
                break
            reply = backend.complete(request)
            self._note(reply)
        return reply

    def _note(self, reply: LlmReply) -> None:
        """Keep each model's last refusal (a status code, never the request), so the host can see why it was skipped."""
        if not reply.ok:
            self.last_refusals[reply.model_id.split("@")[0]] = (
                f"{reply.error} at {time.strftime('%H:%M UTC', time.gmtime())}"
            )

    def parse(self, question: str) -> ParsedQuestion | None:
        if not self.on:
            raise LiveUnavailable("The live question reader is off on this copy of the site.")
        reply = self.complete(parse_request(f"site-parse|{question}", question))
        if not reply.ok:
            raise LiveUnavailable("The live model is busy. Try again in a minute.")
        return parsed_question_from_model(reply.text, question)

    def read_page(self, title: str, text: str) -> tuple[PageTimeline, ExtractionTally]:
        if not self.on:
            raise LiveUnavailable("Adding people needs the live model, which is off on this copy of the site.")
        page = page_from_text(title, text[:MAX_ADDED_CHARS])
        tally = ExtractionTally()
        timeline = PageTimeline(page.link, title, {name_key(title)})
        for number, (request, paragraphs) in enumerate(extraction_requests(page), start=1):
            reply = self.complete(request)
            if not reply.ok:
                raise LiveUnavailable("The live model is busy. Try again in a minute.")
            found = facts_from_extraction(reply.text, f"{page.link}#part{number}", paragraphs, tally)
            if found is not None:
                timeline.names.update(name_key(alias) for alias in found.aliases)
                timeline.facts.extend(found.facts)
        return timeline, tally


def page_from_text(title: str, text: str) -> Page:
    link = "/added/" + "_".join(title.split())
    blocks = [block.strip() for block in re.split(r"\n\s*\n|\n(?==)", text) if block.strip()]
    paragraphs = tuple(
        Paragraph(f"{link}#p{number}", link, title, " ".join(block.split()))
        for number, block in enumerate(blocks)
        if not block.startswith("=")
    )
    return Page(link, paragraphs)


def wikipedia_text(url: str) -> tuple[str, str]:
    """The plain text of an English Wikipedia article, through Wikipedia's own API."""
    match = WIKIPEDIA_LINK.match(url.strip())
    if match is None:
        raise LiveUnavailable(
            "Only English Wikipedia article links can be added, like https://en.wikipedia.org/wiki/Ada_Lovelace."
        )
    params = {
        "action": "query",
        "prop": "extracts",
        "explaintext": "1",
        "redirects": "1",
        "format": "json",
        "titles": unquote(match["title"]).replace("_", " "),
    }
    try:
        response = httpx.get(WIKIPEDIA_API, params=params, headers={"User-Agent": SITE_USER_AGENT}, timeout=20)
        response.raise_for_status()
    except httpx.HTTPError as error:
        raise LiveUnavailable("Wikipedia could not be reached just now.") from error
    pages = response.json().get("query", {}).get("pages", {})
    for page in pages.values():
        if "extract" in page and page["extract"].strip():
            return str(page["title"]), str(page["extract"])
    raise LiveUnavailable("Wikipedia has no article at that link.")
