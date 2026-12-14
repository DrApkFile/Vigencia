"""G1+, the labelled second run: the model answers from the graph's dated facts and the paragraphs they came from.

Fixed on 14 Dec before any G1+ answer existed (decision log, 14 Dec 09:30). The answer prompt is the one every
other arm uses. The facts are the subject's facts for the question's relation, the ones the interval read
chose first and then the rest by start date; when the relation has none, all the subject's facts. Their source
paragraphs follow, deduplicated, at most as many as the retrieval arms get.
"""

from collections.abc import Sequence
from typing import Final

from vigencia.contexts import PARAGRAPH_SEPARATOR
from vigencia.llm.requests import LlmRequest
from vigencia.prompts import answer_request
from vigencia.timeline import ChosenFact, DatedFact
from vigencia.timeparse import describe_month
from vigencia.timeqa import Paragraph, Question

GRAPH_PLUS_ARM: Final = "G1plus"
GRAPH_PLUS_FACTS: Final = 10
GRAPH_PLUS_PARAGRAPHS: Final = 10


def dates_text(fact: DatedFact) -> str:
    start = describe_month(fact.start) if fact.start is not None else "unknown start"
    if fact.end is not None:
        return f"{start} to {describe_month(fact.end)}"
    return f"{start} onwards" if fact.ongoing else f"from {start}"


def ordered_facts(
    chosen: Sequence[ChosenFact], relation_facts: Sequence[DatedFact], subject_facts: Sequence[DatedFact]
) -> list[DatedFact]:
    pool = relation_facts if relation_facts else subject_facts
    first = [item.fact for item in chosen]
    first_ids = {fact.fact_id for fact in first}
    rest = sorted(
        (fact for fact in pool if fact.fact_id not in first_ids),
        key=lambda fact: (fact.start is None, fact.start or 0, fact.fact_id),
    )
    return [*first, *rest][:GRAPH_PLUS_FACTS]


def graph_plus_context(title: str, facts: Sequence[DatedFact], paragraphs: dict[str, Paragraph]) -> str:
    lines = [f"- {fact.relation_label.replace('_', ' ')}: {fact.value} ({dates_text(fact)})" for fact in facts]
    source_ids = list(dict.fromkeys(fact.source_paragraph_id for fact in facts))
    sources = [f"[{title}] {paragraphs[pid].text.strip()}" for pid in source_ids if pid in paragraphs][
        :GRAPH_PLUS_PARAGRAPHS
    ]
    return (
        f"Dated facts about {title}, read from its timeline:\n"
        + "\n".join(lines)
        + "\n\nThe paragraphs these facts come from:\n\n"
        + PARAGRAPH_SEPARATOR.join(sources)
    )


def graph_plus_request(question: Question, context: str) -> LlmRequest:
    return answer_request(f"{GRAPH_PLUS_ARM}|{question.question_id}", question.text, context)
