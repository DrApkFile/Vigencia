"""Score every arm on a question set from cached replies only: no key, no network beyond the local HydraDB."""

import argparse
import asyncio
import json
import random
from collections import Counter
from collections.abc import Callable, Sequence
from dataclasses import asdict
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
from vigencia.question_sets import QuestionSet, question_key, question_sets_of
from vigencia.stats import compare_paired, compare_paired_scores
from vigencia.store import open_graph, read_subject_facts, resolve_subject, store_timelines
from vigencia.timeline import DatedFact, ReadPolicy, facts_in_window, shuffled_dates
from vigencia.timeqa import Question, SplitName, load_pages, page_link_of
from vigencia.vectors import Embeddings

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
) -> tuple[dict[str, dict[str, str]], dict[str, str]]:
    """G1 reads HydraDB with the time window; G0 ignores time (latest start); GR reads shuffled dates.

    Also returns, for each question G1 leaves "not on record", the step where the graph found nothing.
    """
    answers: dict[str, dict[str, str]] = {"G1": {}, "G0": {}, "GR": {}}
    g1_empty_at: dict[str, str] = {}
    async with open_graph(namespace) as graph:
        await store_timelines(graph, timelines)
        for question in questions:
            key = question_key(question)
            parsed = parses[key]
            entity = await resolve_subject(graph, parsed.subject) if parsed is not None else ""
            if parsed is None or not entity.startswith("subject:"):
                g1_empty_at[key] = "question_not_parsed" if parsed is None else "subject_not_in_graph"
                for by_question in answers.values():
                    by_question[key] = NOT_ON_RECORD
                continue
            everything = await read_subject_facts(graph, entity)
            facts = [f for f in everything if f.relation_label == parsed.relation_label]
            in_window = facts_in_window(facts, parsed.window, POLICY)
            answers["G1"][key] = in_window[0].fact.value if in_window else NOT_ON_RECORD
            if not in_window:
                g1_empty_at[key] = "no_fact_in_window" if facts else "no_fact_for_relation"
            latest = sorted((f for f in facts if f.start is not None), key=lambda f: (-(f.start or 0), f.fact_id))
            answers["G0"][key] = latest[0].value if latest else NOT_ON_RECORD
            shuffled = [f for f in shuffled_for(entity, everything) if f.relation_label == parsed.relation_label]
            shuffled_read = facts_in_window(shuffled, parsed.window, POLICY)
            answers["GR"][key] = shuffled_read[0].fact.value if shuffled_read else NOT_ON_RECORD
    return answers, g1_empty_at


def stale_by_key(questions: Sequence[Question]) -> dict[str, frozenset[str]]:
    by_split: dict[SplitName, list[Question]] = {}
    for question in questions:
        by_split.setdefault(question.split, []).append(question)
    stale: dict[str, frozenset[str]] = {}
    for split, in_split in by_split.items():
        by_id = stale_values_by_question(split, in_split)
        stale |= {question_key(q): by_id[q.question_id] for q in in_split}
    return stale


def paired_vs_g1(
    scored: dict[str, list[ScoredAnswer]], keep: Callable[[ScoredAnswer], bool]
) -> dict[str, dict[str, object]]:
    """G1 against every other arm on the same kept questions: EM with McNemar, and the trust score."""

    def rows_of(arm: str) -> list[ScoredAnswer]:
        return [r for r in scored[arm] if keep(r)]

    g1 = rows_of("G1")
    return {
        f"G1_vs_{arm}": {
            **asdict(compare_paired([r.exact for r in g1], [r.exact for r in rows_of(arm)])),
            "trust": asdict(compare_paired_scores([r.trust for r in g1], [r.trust for r in rows_of(arm)])),
        }
        for arm in sorted(scored)
        if arm != "G1" and g1 and [r.question_id for r in rows_of(arm)] == [r.question_id for r in g1]
    }


def comparisons(scored: dict[str, list[ScoredAnswer]], question_set: QuestionSet) -> dict[str, object]:
    """Paired comparisons on the whole set, per split, and, for test, without pages shared with dev."""
    by_split = (
        {split: paired_vs_g1(scored, lambda r, s=split: r.split == s) for split in question_set.splits}
        if len(question_set.splits) > 1
        else {}
    )
    without_shared: dict[str, object] = {}
    if question_set.page_pool() == "test.hard":
        shared = set(question_set.pages) & set(load_pages("dev.hard"))

        def not_shared(row: ScoredAnswer) -> bool:
            return page_link_of(row.question_id) not in shared

        without_shared = {
            "shared_pages": sorted(shared),
            "questions_left": sum(1 for r in scored["G1"] if not_shared(r)),
            "arms": {arm: summarise([r for r in rows if not_shared(r)]) for arm, rows in sorted(scored.items())},
            "paired_em_vs_G1": paired_vs_g1(scored, not_shared),
        }
    return {
        "paired_em_vs_G1": paired_vs_g1(scored, lambda _: True),
        "paired_em_vs_G1_by_split": by_split,
        "without_pages_shared_with_dev": without_shared,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--batch", default="dev1")
    parser.add_argument("--set", dest="question_set", default="dev")
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    manifest = json.loads((WORK_DIR / "batches" / args.batch / "manifest.json").read_text(encoding="utf-8"))
    question_set = question_sets_of(manifest)[args.question_set]
    model_id: str = manifest["model_id"]
    cache = ReplyCache(CACHE_DIR, model_id)

    def text_of(request: LlmRequest) -> str | None:
        reply = cache.successful(request.request_id(model_id))
        return reply.text if reply is not None else None

    questions = question_set.questions()
    pages = load_pages(question_set.page_pool())
    stale = stale_by_key(questions)
    embeddings_from = manifest.get("embeddings_from")
    embeddings = Embeddings.load(WORK_DIR / "kaggle" / str(embeddings_from)) if embeddings_from else None
    scored: dict[str, list[ScoredAnswer]] = {}

    contexts = BaselineContexts.of(pages, embeddings)
    for question in questions:
        for arm, request in contexts.requests_for(question).items():
            scored.setdefault(arm, []).append(
                score_answer(arm, question, text_of(request), stale[question_key(question)])
            )

    parse_sources: dict[str, int] = {}
    parses: dict[str, ParsedQuestion | None] = {}
    unparsed: set[str] = set()
    for question in questions:
        parsed, source = parse_question(
            question, text_of(parse_request(f"parse|{question.question_id}", question.text))
        )
        parses[question_key(question)] = parsed
        if source == "reply_missing":
            unparsed.add(question_key(question))
        parse_sources[source] = parse_sources.get(source, 0) + 1
    tally = ExtractionTally()
    timelines = [
        build_page_timeline(pages[link], text_of, tally, question_set.part_chars) for link in question_set.pages
    ]
    namespace = f"vigencia-{args.batch}-{question_set.name}-{model_id}".replace("@", "-").replace(".", "-")
    graph_by_arm, g1_empty_at = asyncio.run(graph_answers(questions, parses, timelines, namespace))
    g1_empty_on_answerable = Counter(
        g1_empty_at[question_key(q)] for q in questions if q.answerable and question_key(q) in g1_empty_at
    )
    for arm, by_question in graph_by_arm.items():
        scored[arm] = [
            score_answer(
                arm, q, None if question_key(q) in unparsed else by_question[question_key(q)], stale[question_key(q)]
            )
            for q in questions
        ]

    out: Path = args.out or EVIDENCE_DIR / args.batch / question_set.name
    out.mkdir(parents=True, exist_ok=True)
    arm_summaries = {arm: summarise(rows) for arm, rows in sorted(scored.items())}
    by_split = {
        split: {arm: summarise([r for r in rows if r.split == split]) for arm, rows in sorted(scored.items())}
        for split in question_set.splits
    }

    summary: dict[str, object] = {
        "batch": args.batch,
        "set": question_set.name,
        "splits": list(question_set.splits),
        "model_id": model_id,
        "questions": len(questions),
        "pages": len(question_set.pages),
        "page_part_chars": question_set.part_chars,
        "parse_sources": parse_sources,
        "extraction": {"facts_kept": tally.facts_kept, "dropped": dict(tally.dropped)},
        "g1_not_on_record_for_answerable_by_step": dict(g1_empty_on_answerable.most_common()),
        "arms": arm_summaries,
        "arms_by_split": by_split if len(question_set.splits) > 1 else {},
        **comparisons(scored, question_set),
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
