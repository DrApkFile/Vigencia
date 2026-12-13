"""Turn raw model text into checked values. Anything that does not check out is dropped and counted, never guessed."""

import json
import re
from collections import Counter
from dataclasses import dataclass, field
from typing import Final, cast

from vigencia.question_parse import ParsedQuestion, TimeWindow, parse_time_clause
from vigencia.relations import RELATION_LABELS
from vigencia.timeline import DatedFact
from vigencia.timeparse import parse_iso_end, parse_iso_month
from vigencia.timeqa import Paragraph

FENCE: Final = re.compile(r"^\s*```(?:json)?\s*|\s*```\s*$")
SPACES: Final = re.compile(r"\s+")
NOT_WORD_CHARACTERS: Final = re.compile(r"[\W_]+")
SHORTEST_QUOTE_CHARACTERS: Final = 8
FACT_START: Final = re.compile(r'\{\s*"subject"')


def json_object_in(text: str) -> dict[str, object] | None:
    stripped = FENCE.sub("", text.strip())
    start, end = stripped.find("{"), stripped.rfind("}")
    if start < 0 or end <= start:
        return None
    try:
        value: object = json.loads(stripped[start : end + 1])
    except json.JSONDecodeError:
        return None
    return cast(dict[str, object], value) if isinstance(value, dict) else None


def salvaged_fact_objects(text: str) -> list[object]:
    """Recover the complete fact objects from a reply that was cut short or broke JSON part way through."""
    decoder = json.JSONDecoder()
    facts: list[object] = []
    start = FACT_START.search(text)
    while start is not None:
        try:
            value, end = decoder.raw_decode(text, start.start())
        except json.JSONDecodeError:
            start = FACT_START.search(text, start.end())
            continue
        facts.append(value)
        start = FACT_START.search(text, end)
    return facts


def _squeezed(text: str) -> str:
    return SPACES.sub(" ", text).strip().lower()


def _letters_and_digits(text: str) -> str:
    """TimeQA pages are tokenised ("U.S ." , "posts ,"), so quotes are compared on letters and digits only."""
    return NOT_WORD_CHARACTERS.sub("", text).lower()


def _string(record: dict[str, object], key: str) -> str | None:
    value = record.get(key)
    return value.strip() if isinstance(value, str) and value.strip() else None


@dataclass
class ExtractionTally:
    facts_kept: int = 0
    dropped: Counter[str] = field(default_factory=lambda: Counter[str]())


@dataclass(frozen=True)
class PagePartFacts:
    aliases: tuple[str, ...]
    facts: tuple[DatedFact, ...]


def facts_from_extraction(
    text: str, part_label: str, paragraphs: dict[int, Paragraph], tally: ExtractionTally
) -> PagePartFacts | None:
    """Keep a fact only if its relation is known, it has a date that parses, and its quote is in its paragraph."""
    reply = json_object_in(text)
    if reply is None:
        salvaged = salvaged_fact_objects(text)
        if not salvaged:
            tally.dropped["reply_not_json"] += 1
            return None
        tally.dropped["reply_cut_short_facts_salvaged"] += 1
        reply = {"facts": salvaged}
    raw_aliases = reply.get("subject_aliases")
    aliases = tuple(
        a.strip()
        for a in (cast(list[object], raw_aliases) if isinstance(raw_aliases, list) else [])
        if isinstance(a, str) and a.strip()
    )
    raw_facts = reply.get("facts")
    if not isinstance(raw_facts, list):
        tally.dropped["facts_missing"] += 1
        return PagePartFacts(aliases, ())
    kept: list[DatedFact] = []
    for position, raw in enumerate(cast(list[object], raw_facts)):
        if not isinstance(raw, dict):
            tally.dropped["fact_not_object"] += 1
            continue
        fact = _checked_fact(cast(dict[str, object], raw), f"{part_label}#f{position}", paragraphs, tally)
        if fact is not None:
            kept.append(fact)
    tally.facts_kept += len(kept)
    return PagePartFacts(aliases, tuple(kept))


def _checked_fact(
    raw: dict[str, object], fact_id: str, paragraphs: dict[int, Paragraph], tally: ExtractionTally
) -> DatedFact | None:
    result = _fact_or_drop_reason(raw, fact_id, paragraphs)
    if isinstance(result, str):
        tally.dropped[result] += 1
        return None
    return result


def _fact_or_drop_reason(raw: dict[str, object], fact_id: str, paragraphs: dict[int, Paragraph]) -> DatedFact | str:
    subject, relation, value, quote = (_string(raw, key) for key in ("subject", "relation", "value", "quote"))
    if subject is None or value is None or quote is None:
        return "field_missing"
    if relation not in RELATION_LABELS:
        return "relation_unknown"
    paragraph = _quoted_paragraph(raw.get("paragraph"), quote, paragraphs)
    if isinstance(paragraph, str):
        return paragraph
    dates = _fact_dates(raw.get("start"), raw.get("end"))
    if isinstance(dates, str):
        return dates
    return DatedFact(
        fact_id=fact_id,
        subject=subject,
        relation_label=relation,
        value=value,
        start=dates[0],
        end=dates[1],
        ongoing=raw.get("ongoing") is True,
        source_paragraph_id=paragraph.paragraph_id,
        source_sentence=quote,
    )


def _quoted_paragraph(number: object, quote: str, paragraphs: dict[int, Paragraph]) -> Paragraph | str:
    paragraph = paragraphs.get(number) if isinstance(number, int) else None
    if paragraph is None:
        return "paragraph_not_in_part"
    quoted = _letters_and_digits(quote)
    if len(quoted) < SHORTEST_QUOTE_CHARACTERS:
        return "quote_too_short"
    if quoted not in _letters_and_digits(paragraph.text):
        return "quote_not_in_paragraph"
    return paragraph


def _fact_dates(start_text: object, end_text: object) -> tuple[int | None, int | None] | str:
    start = parse_iso_month(start_text) if isinstance(start_text, str) else None
    end = parse_iso_end(end_text) if isinstance(end_text, str) else None
    if (isinstance(start_text, str) and start is None) or (isinstance(end_text, str) and end is None):
        return "date_unreadable"
    if start is None and end is None:
        return "undated"
    return start, end


def parsed_question_from_model(text: str, question: str) -> ParsedQuestion | None:
    """Accept the model's parse only if its subject is copied from the question and its time clause reads."""
    reply = json_object_in(text)
    if reply is None:
        return None
    subject, relation = _string(reply, "subject"), _string(reply, "relation")
    time_relation, time_start = _string(reply, "time_relation"), _string(reply, "time_start")
    if subject is None or relation not in RELATION_LABELS or time_relation is None or time_start is None:
        return None
    if _squeezed(subject) not in _squeezed(question):
        return None
    time_end = _string(reply, "time_end")
    clause = f"{time_relation} {time_start}" + (f" and {time_end}" if time_relation == "between" and time_end else "")
    window: TimeWindow | None = parse_time_clause(clause)
    if window is None:
        return None
    return ParsedQuestion(subject=subject, relation_label=relation, window=window)
