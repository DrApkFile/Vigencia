"""G1sg: the graph read with SelfGraph's own valid time instead of our date code.

The timelines are the same as G1's (same extraction, same cached model replies). They are stored with
`native_store`, one relation version per spell, and each question's window is a SelfGraph range read. No model call
is made at answer time beyond G1's own question parse, so this run needs no new Kaggle batch.

`parity --set dev` compares G1sg with G1 question by question. `score --set dev|test` writes the evidence once,
as a labelled run (native1) next to test1.
"""

import argparse
import asyncio
import json
import sys
import time
from collections import Counter
from dataclasses import asdict
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))

from g1plus import load_set
from run_eval import POLICY, parse_question, stale_by_key

from vigencia.config import EVIDENCE_DIR, NOT_ON_RECORD
from vigencia.graph import build_page_timeline
from vigencia.llm.cache import ReplyCache
from vigencia.llm.requests import LlmRequest
from vigencia.metrics import ScoredAnswer, as_record, score_answer, summarise
from vigencia.model_output import ExtractionTally
from vigencia.native_store import read_window, store_timelines_native
from vigencia.prompts import parse_request
from vigencia.question_sets import QuestionSet, question_key
from vigencia.stats import compare_paired, compare_paired_scores
from vigencia.store import open_graph, resolve_subject
from vigencia.timeqa import load_pages

ARM = "G1sg"
BATCH = "native1"
SOURCE_BATCH = "test1"
COMPARED_ARMS = ("G1", "A1k10", "A3k10", "A2k10", "A4", "A0")


async def native_answers(
    question_set: QuestionSet, cache: ReplyCache, model_id: str
) -> tuple[dict[str, str], dict[str, Any]]:
    def text_of(request: LlmRequest) -> str | None:
        reply = cache.successful(request.request_id(model_id))
        return reply.text if reply is not None else None

    pages = load_pages(question_set.page_pool())
    timelines = [
        build_page_timeline(pages[link], text_of, ExtractionTally(), question_set.part_chars)
        for link in question_set.pages
    ]
    answers: dict[str, str] = {}
    timing: dict[str, Any] = {}
    async with open_graph(f"vigencia-{BATCH}-{question_set.name}-{int(time.time())}") as graph:
        started = time.perf_counter()
        entities, spells = await store_timelines_native(graph, timelines, POLICY)
        timing.update(store_seconds=round(time.perf_counter() - started, 1), entities=entities, spells=spells)
        reads: list[float] = []
        for question in question_set.questions():
            key = question_key(question)
            parsed, _ = parse_question(question, text_of(parse_request(f"parse|{question.question_id}", question.text)))
            entity = await resolve_subject(graph, parsed.subject) if parsed is not None else ""
            if parsed is None or not entity.startswith("subject:"):
                answers[key] = NOT_ON_RECORD
                continue
            started = time.perf_counter()
            chosen = await read_window(graph, entity, parsed.relation_label, parsed.window, POLICY)
            reads.append(time.perf_counter() - started)
            answers[key] = chosen[0].fact.value if chosen else NOT_ON_RECORD
        reads.sort()
        timing.update(
            reads=len(reads),
            read_ms_median=round(1000 * reads[len(reads) // 2], 1) if reads else None,
            read_ms_p90=round(1000 * reads[int(len(reads) * 0.9)], 1) if reads else None,
        )
    return answers, timing


def g1_records(set_name: str) -> dict[tuple[str, str], dict[str, Any]]:
    path = EVIDENCE_DIR / SOURCE_BATCH / set_name / "G1.jsonl"
    return {(r["split"], r["question_id"]): r for r in map(json.loads, path.open(encoding="utf-8"))}


def parity(set_name: str) -> None:
    if set_name != "dev":
        raise SystemExit("parity reads answers before scoring; run it on dev only")
    manifest, question_set, cache = load_set(set_name)
    answers, timing = asyncio.run(native_answers(question_set, cache, str(manifest["model_id"])))
    g1 = g1_records(set_name)
    outcome: Counter[str] = Counter()
    for question in question_set.questions():
        mine = answers[question_key(question)]
        theirs = g1[(question.split, question.question_id)]["prediction"]
        kind = "same" if mine == theirs else ("g1_only_answers" if mine == NOT_ON_RECORD else "differs")
        outcome[kind] += 1
        if kind != "same":
            print(json.dumps({"q": question.text, "gold": question.targets, "G1sg": mine, "G1": theirs}))
    print(json.dumps({"timing": timing, "agreement_with_G1": dict(outcome)}))


def score(set_name: str) -> None:
    manifest, question_set, cache = load_set(set_name)
    model_id = str(manifest["model_id"])
    answers, timing = asyncio.run(native_answers(question_set, cache, model_id))
    questions = question_set.questions()
    stale = stale_by_key(questions)
    rows: list[ScoredAnswer] = [
        score_answer(ARM, q, answers[question_key(q)], stale[question_key(q)]) for q in questions
    ]
    source = EVIDENCE_DIR / SOURCE_BATCH / set_name
    others: dict[str, dict[tuple[str, str], dict[str, Any]]] = {
        arm: {(r["split"], r["question_id"]): r for r in map(json.loads, (source / f"{arm}.jsonl").open())}
        for arm in COMPARED_ARMS
        if (source / f"{arm}.jsonl").exists()
    }

    def paired(rows_kept: list[ScoredAnswer]) -> dict[str, object]:
        result: dict[str, object] = {}
        for arm, by_key in others.items():
            theirs = [by_key[(r.split, r.question_id)] for r in rows_kept]
            result[f"{ARM}_vs_{arm}"] = {
                **asdict(compare_paired([r.exact for r in rows_kept], [t["exact"] for t in theirs])),
                "trust": asdict(compare_paired_scores([r.trust for r in rows_kept], [t["trust"] for t in theirs])),
            }
        return result

    out = EVIDENCE_DIR / BATCH / set_name
    out.mkdir(parents=True, exist_ok=True)
    with (out / f"{ARM}.jsonl").open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(as_record(row), ensure_ascii=False) + "\n")
    by_split: dict[str, dict[str, Any]] = {s: summarise([r for r in rows if r.split == s]) for s in question_set.splits}
    summary: dict[str, Any] = {
        "batch": BATCH,
        "source_batch": SOURCE_BATCH,
        "set": set_name,
        "model_id": model_id,
        "questions": len(rows),
        "timing": timing,
        "arm": summarise(rows),
        "arm_by_split": by_split,
        "paired_vs_source_arms": paired(rows),
        "paired_vs_source_arms_by_split": {s: paired([r for r in rows if r.split == s]) for s in question_set.splits},
    }
    (out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({s: v["em"] for s, v in by_split.items()}), json.dumps(timing))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("command", choices=("parity", "score"))
    parser.add_argument("--set", dest="set_name", default="dev")
    args = parser.parse_args()
    (parity if args.command == "parity" else score)(args.set_name)


if __name__ == "__main__":
    main()
