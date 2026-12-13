import re
from dataclasses import dataclass
from functools import cache
from typing import Final

from vigencia.relations import RELATION_KINDS
from vigencia.timeparse import MonthSpan, TimeRelation, parse_time_phrase

TIME_TOKEN: Final = (
    r"(?:(?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)[a-z]*\.?\s+\d{1,4}"
    r"|(?:early|mid|late)\s+\d{1,3}0s|\d{1,3}0s|\d{1,4})"
)
TIME_RELATIONS: Final[dict[str, TimeRelation]] = {
    "in": "in",
    "between": "between",
    "before": "before",
    "after": "after",
}
TIME_CLAUSE_BODY: Final = rf"(?:in|between|before|after)\s+{TIME_TOKEN}(?:\s+and\s+{TIME_TOKEN})?"
TIME_CLAUSE: Final = re.compile(
    rf"^(?P<relation>in|between|before|after)\s+(?P<first>{TIME_TOKEN})(?:\s+and\s+(?P<second>{TIME_TOKEN}))?$"
)


@dataclass(frozen=True)
class TimeWindow:
    relation: TimeRelation
    span: MonthSpan


@dataclass(frozen=True)
class ParsedQuestion:
    subject: str
    relation_label: str
    window: TimeWindow


def parse_time_clause(text: str) -> TimeWindow | None:
    match = TIME_CLAUSE.match(" ".join(text.split()))
    if match is None:
        return None
    first = parse_time_phrase(match["first"])
    if first is None:
        return None
    relation = TIME_RELATIONS[match["relation"]]
    if relation != "between":
        return None if match["second"] else TimeWindow(relation, first)
    second = parse_time_phrase(match["second"] or "")
    if second is None or second.last < first.first:
        return None
    return TimeWindow("between", MonthSpan(first.first, second.last))


@cache
def _template_patterns() -> tuple[tuple[re.Pattern[str], str], ...]:
    patterns: list[tuple[re.Pattern[str], str]] = []
    for kind in RELATION_KINDS:
        for template in kind.question_templates:
            escaped = re.escape(" ".join(template.split()))
            body = escaped.replace(r"\{subject\}", r"(?P<subject>.+)").replace(
                r"\{time\}", f"(?P<time>{TIME_CLAUSE_BODY})"
            )
            patterns.append((re.compile(f"^{body}$"), kind.label))
    return tuple(patterns)


def parse_with_templates(question: str) -> tuple[ParsedQuestion, ...]:
    cleaned = " ".join(question.split())
    parses: list[ParsedQuestion] = []
    for pattern, label in _template_patterns():
        match = pattern.match(cleaned)
        if match is None:
            continue
        window = parse_time_clause(match["time"])
        if window is not None:
            parses.append(ParsedQuestion(match["subject"].strip(), label, window))
    return tuple(dict.fromkeys(parses))


def only_template_parse(question: str) -> ParsedQuestion | None:
    parses = parse_with_templates(question)
    if not parses:
        return None
    shortest = min(len(parse.subject) for parse in parses)
    most_specific = [parse for parse in parses if len(parse.subject) == shortest]
    return most_specific[0] if len(most_specific) == 1 else None
