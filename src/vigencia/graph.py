"""Page timelines built from checked extraction replies, subject resolution and the code-only graph answer."""

import re
from collections.abc import Callable, Iterable
from dataclasses import dataclass, field
from typing import Final, Literal

from vigencia.config import NOT_ON_RECORD
from vigencia.contexts import numbered_page_part, page_parts, page_title
from vigencia.llm.requests import LlmRequest
from vigencia.model_output import ExtractionTally, facts_from_extraction
from vigencia.prompts import extract_request
from vigencia.question_parse import ParsedQuestion
from vigencia.timeline import ChosenFact, DatedFact, ReadPolicy, fact_span, facts_in_window
from vigencia.timeqa import Page, Paragraph

PAGE_PART_CHARS: Final = 6_000
PARENTHETICAL: Final = re.compile(r"\s*\([^)]*\)\s*$")
Refusal = Literal["subject_not_found", "subject_ambiguous", "no_fact_in_window", "reply_missing"]


def name_key(name: str) -> str:
    return " ".join(re.sub(r"[^\w\s]", " ", name.lower()).split())


@dataclass
class PageTimeline:
    link: str
    title: str
    names: set[str] = field(default_factory=lambda: set[str]())
    facts: list[DatedFact] = field(default_factory=lambda: list[DatedFact]())

    def subject_facts(self) -> list[DatedFact]:
        return [fact for fact in self.facts if name_key(fact.subject) in self.names]


def extraction_requests(page: Page, part_chars: int = PAGE_PART_CHARS) -> list[tuple[LlmRequest, dict[int, Paragraph]]]:
    title = page_title(page)
    return [
        (extract_request(f"extract|{page.link}|{number}", title, numbered_page_part(part)), dict(part))
        for number, part in enumerate(page_parts(page, part_chars), start=1)
    ]


def build_page_timeline(
    page: Page,
    reply_text_of: Callable[[LlmRequest], str | None],
    tally: ExtractionTally,
    part_chars: int = PAGE_PART_CHARS,
) -> PageTimeline:
    """`reply_text_of` returns the cached extraction reply for one request, or None when it has not been run."""
    title = page_title(page)
    timeline = PageTimeline(page.link, title, {name_key(title), name_key(PARENTHETICAL.sub("", title))})
    for part_number, (request, paragraphs) in enumerate(extraction_requests(page, part_chars), start=1):
        text = reply_text_of(request)
        if text is None:
            tally.dropped["reply_missing"] += 1
            continue
        found = facts_from_extraction(text, f"{page.link}#part{part_number}", paragraphs, tally)
        if found is None:
            continue
        timeline.names.update(name_key(alias) for alias in found.aliases)
        timeline.facts.extend(found.facts)
    return timeline


@dataclass(frozen=True)
class SubjectIndex:
    by_name: dict[str, tuple[str, ...]]

    @classmethod
    def of(cls, timelines: Iterable[PageTimeline]) -> "SubjectIndex":
        by_name: dict[str, list[str]] = {}
        for timeline in timelines:
            for name in timeline.names:
                by_name.setdefault(name, []).append(timeline.link)
        return cls({name: tuple(sorted(set(links))) for name, links in by_name.items()})

    def resolve(self, subject: str) -> str | Refusal:
        links = self.by_name.get(name_key(subject), ())
        if not links:
            return "subject_not_found"
        return links[0] if len(links) == 1 else "subject_ambiguous"


def latest_first(facts: Iterable[DatedFact], policy: ReadPolicy) -> list[ChosenFact]:
    dated = [ChosenFact(fact, span) for fact in facts if (span := fact_span(fact, policy)) is not None]
    return sorted(dated, key=lambda chosen: (-chosen.span.first, chosen.fact.fact_id))


@dataclass(frozen=True)
class GraphRead:
    page_link: str | None
    chosen: tuple[ChosenFact, ...]
    refusal: Refusal | None

    @property
    def answer(self) -> str:
        return self.chosen[0].fact.value if self.chosen else NOT_ON_RECORD


def read_graph(
    parsed: ParsedQuestion,
    subjects: SubjectIndex,
    timelines: dict[str, PageTimeline],
    policy: ReadPolicy,
    use_time: bool = True,
) -> GraphRead:
    """Resolve the subject to exactly one page, then read that subject's facts for the relation.

    With `use_time` off (the G0 ablation) every fact of the relation is returned, latest start first.
    """
    resolved = subjects.resolve(parsed.subject)
    if resolved in ("subject_not_found", "subject_ambiguous"):
        return GraphRead(None, (), resolved)
    facts = [f for f in timelines[resolved].subject_facts() if f.relation_label == parsed.relation_label]
    chosen = tuple(facts_in_window(facts, parsed.window, policy) if use_time else latest_first(facts, policy))
    return GraphRead(resolved, chosen, None if chosen else "no_fact_in_window")
