"""The baseline arms' model requests, built the same way for the batch export and for scoring."""

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Final

from vigencia.contexts import PARAGRAPH_SEPARATOR, page_title, paragraphs_context, whole_page_context
from vigencia.llm.requests import LlmRequest
from vigencia.prompts import NO_CONTEXT, answer_request
from vigencia.retrieval import Bm25Index
from vigencia.timeline import ChosenFact, DatedFact
from vigencia.timeparse import describe_month
from vigencia.timeqa import Page, Paragraph, Question

BM25_DEPTHS: Final = (5, 10, 20)


@dataclass(frozen=True)
class BaselineContexts:
    pages: dict[str, Page]
    titles: dict[str, str]
    paragraphs: dict[str, Paragraph]
    paragraph_index: Bm25Index
    page_index: Bm25Index

    @classmethod
    def of(cls, pages: dict[str, Page]) -> "BaselineContexts":
        titles = {link: page_title(page) for link, page in pages.items()}
        paragraphs = {p.paragraph_id: p for page in pages.values() for p in page.paragraphs}
        return cls(
            pages=pages,
            titles=titles,
            paragraphs=paragraphs,
            paragraph_index=Bm25Index([(p.paragraph_id, p.text) for p in paragraphs.values()]),
            page_index=Bm25Index([(link, titles[link] + "\n" + page.text) for link, page in pages.items()]),
        )

    def requests_for(self, question: Question) -> dict[str, LlmRequest]:
        qid, text = question.question_id, question.text
        requests = {"A0": answer_request(f"A0|{qid}", text, NO_CONTEXT)}
        hits = self.paragraph_index.search(text, max(BM25_DEPTHS))
        for depth in BM25_DEPTHS:
            chosen = [self.paragraphs[hit.doc_id] for hit in hits[:depth]]
            requests[f"A2k{depth}"] = answer_request(f"A2k{depth}|{qid}", text, paragraphs_context(chosen, self.titles))
        top_page = self.page_index.search(text, 1)
        if top_page:
            context = whole_page_context(self.pages[top_page[0].doc_id])
            requests["A4"] = answer_request(f"A4|{qid}", text, context)
        requests["A5"] = answer_request(f"A5|{qid}", text, whole_page_context(self.pages[question.page_link]))
        return requests


GRAPH_CONTEXT_FACTS: Final = 3
NO_GRAPH_FACT: Final = "(The timeline holds no fact for this subject and relation at that time.)"


def graph_context(title: str, chosen: Sequence[ChosenFact]) -> str:
    """The facts the interval read chose, best first, each with its dates and the sentence it came from."""
    if not chosen:
        return NO_GRAPH_FACT
    lines = [
        f"[{title}] {item.fact.value} ({_dates_text(item.fact)}). Source: {item.fact.source_sentence}"
        for item in chosen[:GRAPH_CONTEXT_FACTS]
    ]
    return PARAGRAPH_SEPARATOR.join(lines)


def _dates_text(fact: DatedFact) -> str:
    start = describe_month(fact.start) if fact.start is not None else "unknown start"
    if fact.end is not None:
        return f"{start} to {describe_month(fact.end)}"
    return f"{start} onwards" if fact.ongoing else f"from {start}"


def graph_answer_request(question: Question, title: str, chosen: Sequence[ChosenFact]) -> LlmRequest:
    return answer_request(f"G1llm|{question.question_id}", question.text, graph_context(title, chosen))
