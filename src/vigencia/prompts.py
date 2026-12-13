from typing import Final

from vigencia.config import NOT_ON_RECORD
from vigencia.llm.requests import Decoding, LlmRequest
from vigencia.relations import relation_vocabulary_text

ANSWER_DECODING: Final = Decoding(max_output_tokens=64)
PARSE_DECODING: Final = Decoding(max_output_tokens=200)
EXTRACT_DECODING: Final = Decoding(max_output_tokens=4096)

NO_CONTEXT: Final = "(No documents are given. Answer from what you know.)"

ANSWER_TEMPLATE: Final = """Answer the question using the context.

Context:
{context}

Question: {question}

Reply with the answer only: the name or phrase exactly as the context writes it, with no explanation.
If the context does not say what it was at that time, reply exactly: {not_on_record}"""

PARSE_TEMPLATE: Final = """Read the question and fill in a JSON object describing it. Do not answer the question.

Fields:
- "subject": the person, organisation or place the question is about, copied exactly as the question writes it.
- "relation": one label from the list below.
- "time_relation": "in", "between", "before" or "after".
- "time_start": the first time the question mentions, written as "Apr 1987", "1987" or "late 1980s".
- "time_end": the second time when time_relation is "between", written the same way; otherwise null.

Relation labels:
{vocabulary}

Question: {question}

Reply with the JSON object only."""

EXTRACT_TEMPLATE: Final = """Below is part of a page about {title}. List every dated fact in it.

Page part (paragraphs are numbered):
{numbered_paragraphs}

Reply with one JSON object:
{{"subject_aliases": [other names this page uses for {title}],
 "facts": [{{"subject": ..., "relation": ..., "value": ..., "start": ..., "end": ..., "ongoing": ..., "paragraph": ...,
 "quote": ...}}]}}

Fields of a fact:
- "subject": who or what the fact is about. Write "{title}" when it is the page's own subject.
- "relation": one label from the list below.
- "value": the team, position, organisation, person, place or name, copied exactly as the page writes it.
- "start": when it began, as "YYYY" or "YYYY-MM", or null if the page gives no start.
- "end": when it ended, as "YYYY" or "YYYY-MM", or null if the page does not say it ended.
- "ongoing": true only when the page says it is still true; otherwise false.
- "paragraph": the number of the paragraph the fact comes from.
- "quote": the sentence the fact comes from, copied exactly.

Rules:
- One fact per value and period. Two separate spells at the same team are two facts.
- Work out dates the page implies from nearby sentences (for example "the following season" or "two years
  later"), and give the dates you worked out.
- Leave out facts with no date at all.

Relation labels:
{vocabulary}

Reply with the JSON object only, written compactly with no indentation."""


def answer_request(label: str, question: str, context: str) -> LlmRequest:
    prompt = ANSWER_TEMPLATE.format(context=context, question=question, not_on_record=NOT_ON_RECORD)
    return LlmRequest("answer", label, prompt, ANSWER_DECODING)


def parse_request(label: str, question: str) -> LlmRequest:
    prompt = PARSE_TEMPLATE.format(vocabulary=relation_vocabulary_text(), question=question)
    return LlmRequest("parse", label, prompt, PARSE_DECODING)


def extract_request(label: str, title: str, numbered_paragraphs: str) -> LlmRequest:
    prompt = EXTRACT_TEMPLATE.format(
        title=title, numbered_paragraphs=numbered_paragraphs, vocabulary=relation_vocabulary_text()
    )
    return LlmRequest("extract", label, prompt, EXTRACT_DECODING)
