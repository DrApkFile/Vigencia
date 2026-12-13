"""Score every arm on a question set from cached replies only: no key, no network beyond the local HydraDB."""

import argparse
import asyncio
import json
import random
from collections.abc import Sequence
from pathlib import Path

from vigencia.arms import BaselineContexts
from vigencia.config import CACHE_DIR, EVIDENCE_DIR, NOT_ON_RECORD, SEED, WORK_DIR
from vigencia.graph import PageTimeline, build_page_timeline
from vigencia.llm.cache import ReplyCache
from vigencia.llm.requests import LlmRequest
from vigencia.metrics import ScoredAnswer, as_record, score_answer, stale_values_by_question, summarise
from vigencia.model_output import ExtractionTally, parsed_question_from_model
from vigencia.prompts import parse_request
from vigencia.question_parse import ParsedQuestion, only_template_parse
from vigencia.store import open_graph, read_subject_facts, resolve_subject, store_timelines
from vigencia.timeline import DatedFact, ReadPolicy, facts_in_window, shuffled_dates
from vigencia.timeqa import Question, SplitName, load_pages, load_questions

POLICY = ReadPolicy()


def parse_question(question: Question, reply_text: str | None) -> tuple[ParsedQuestion | None, str]:
    template = only_template_parse(question.text)
    if template is not None:
        return template, "template"
    if reply_text is None:
        return None, "reply_missing"
    parsed = parsed_question_from_model(reply_text, question.text)
    return (parsed, "model") if parsed is not None else (None, "model_parse_refused")


def shuffled_for(entity_id: str, facts: Sequence[DatedFact]) -> list[DatedFact]:
    order = list(range(len(facts)))
    random.Random(f"{SEED}|{entity_id}").shuffle(order)
    return shuffled_dates(facts, order)


async def graph_answers(
    questions: Sequence[Question],
    parses: dict[str, ParsedQuestion | None],
    timelines: list[PageTimeline],
    namespace: str,
) -> dict[str, dict[str, str]]:
    """G1 reads HydraDB with the time window; G0 ignores time (latest start); GR reads shuffled dates."""
    answers: dict[str, dict[str, str]] = {"G1": {}, "G0": {}, "GR": {}}
    async with open_graph(namespace) as graph:
        await store_timelines(graph, timelines)
        for question in questions:
            parsed = parses[question.question_id]
            if parsed is None:
                for by_question in answers.values():
                    by_question[question.question_id] = NOT_ON_RECORD
                continue
            entity = await resolve_subject(graph, parsed.subject)
            if not entity.startswith("subject:"):
                for by_question in answers.values():
                    by_question[question.question_id] = NOT_ON_RECORD
                continue
            everything = await read_subject_facts(graph, entity)
            facts = [f for f in everything if f.relation_label == parsed.relation_label]
            in_window = facts_in_window(facts, parsed.window, POLICY)
            answers["G1"][question.question_id] = in_window[0].fact.value if in_window else NOT_ON_RECORD
            latest = sorted((f for f in facts if f.start is not None), key=lambda f: (-(f.start or 0), f.fact_id))
            answers["G0"][question.question_id] = latest[0].value if latest else NOT_ON_RECORD
            shuffled = [f for f in shuffled_for(entity, everything) if f.relation_label == parsed.relation_label]
            shuffled_read = facts_in_window(shuffled, parsed.window, POLICY)
            answers["GR"][question.question_id] = shuffled_read[0].fact.value if shuffled_read else NOT_ON_RECORD
    return answers


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--batch", default="dev1")
    parser.add_argument("--split", default="dev.hard")
    parser.add_argument("--part-chars", type=int, default=12_000)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    split: SplitName = args.split
    manifest = json.loads((WORK_DIR / "batches" / args.batch / "manifest.json").read_text(encoding="utf-8"))
    model_id: str = manifest["model_id"]
    cache = ReplyCache(CACHE_DIR, model_id)

    def text_of(request: LlmRequest) -> str | None:
        reply = cache.successful(request.request_id(model_id))
        return reply.text if reply is not None else None

    wanted = set(manifest["questions"])
    questions = [q for q in load_questions(split) if q.question_id in wanted]
    pages = load_pages(split)
    stale = stale_values_by_question(split, questions)
    scored: dict[str, list[ScoredAnswer]] = {}

    contexts = BaselineContexts.of(pages)
    for question in questions:
        for arm, request in contexts.requests_for(question).items():
            scored.setdefault(arm, []).append(
                score_answer(arm, question, text_of(request), stale[question.question_id])
            )

    parse_sources: dict[str, int] = {}
    parses: dict[str, ParsedQuestion | None] = {}
    question_parse_source: dict[str, str] = {}
    for question in questions:
        parsed, source = parse_question(
            question, text_of(parse_request(f"parse|{question.question_id}", question.text))
        )
        parses[question.question_id] = parsed
        question_parse_source[question.question_id] = source
        parse_sources[source] = parse_sources.get(source, 0) + 1
    tally = ExtractionTally()
    timelines = [build_page_timeline(pages[link], text_of, tally, args.part_chars) for link in manifest["pages"]]
    namespace = f"vigencia-{args.batch}-{model_id}".replace("@", "-").replace(".", "-")
    unparsed = {qid for qid, source in question_parse_source.items() if source == "reply_missing"}
    for arm, by_question in asyncio.run(graph_answers(questions, parses, timelines, namespace)).items():
        scored[arm] = [
            score_answer(
                arm, q, None if q.question_id in unparsed else by_question[q.question_id], stale[q.question_id]
            )
            for q in questions
        ]

    out: Path = args.out or EVIDENCE_DIR / args.batch
    out.mkdir(parents=True, exist_ok=True)
    arm_summaries = {arm: summarise(rows) for arm, rows in sorted(scored.items())}
    summary: dict[str, object] = {
        "batch": args.batch,
        "split": split,
        "model_id": model_id,
        "questions": len(questions),
        "pages": len(manifest["pages"]),
        "parse_sources": parse_sources,
        "extraction": {"facts_kept": tally.facts_kept, "dropped": dict(tally.dropped)},
        "arms": arm_summaries,
    }
    for arm, rows in scored.items():
        with (out / f"{arm}.jsonl").open("w", encoding="utf-8") as handle:
            for row in rows:
                handle.write(json.dumps(as_record(row), ensure_ascii=False) + "\n")
    (out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(f"{'arm':6} {'EM':>6} {'F1':>6} {'trust':>6} {'stale':>6} {'missing':>7}")
    for arm, row in arm_summaries.items():
        cells = (row["em"], row["f1"], row["trust_score"], row["stale_answer_rate"], row["missing_replies"])
        print(f"{arm:6} " + " ".join(f"{cell!s:>6}" for cell in cells))


if __name__ == "__main__":
    main()
