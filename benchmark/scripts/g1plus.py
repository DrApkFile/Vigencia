"""G1+, the labelled second run (decision log, 14 Dec 09:30): build its Kaggle batch, or score it from cached replies.

  build: writes batch test2 (G1+ answer requests for test1's dev and test sets) for the Kaggle notebook.
  score: scores G1+ from the cache and compares it, paired, with test1's arms on the same questions.

  --backend gemini-api writes batch test2-api instead: the test set alone, for the same Gemma weights served by
  the Gemini API (decision log, 14 Dec 13:00), used only if the Kaggle run is cancelled before it starts.

The facts come from the same graph test1 built, from the same cached extraction and parse replies. Questions
whose subject the graph doesn't hold are answered "not on record" without a model call, as G1 answers them.
"""

import argparse
import asyncio
import json
import sys
import time
from collections.abc import Callable
from dataclasses import asdict
from pathlib import Path
from typing import Any, cast

sys.path.insert(0, str(Path(__file__).resolve().parent))

from run_eval import (
    POLICY,
    parse_question,
    stale_by_key,
)

from vigencia.config import CACHE_DIR, EVIDENCE_DIR, NOT_ON_RECORD, WORK_DIR
from vigencia.graph import build_page_timeline
from vigencia.graph_plus import (
    GRAPH_PLUS_ARM,
    graph_plus_context,
    graph_plus_request,
    ordered_facts,
)
from vigencia.llm.batch import export_requests
from vigencia.llm.cache import ReplyCache
from vigencia.llm.requests import LlmRequest
from vigencia.metrics import ScoredAnswer, as_record, score_answer, summarise
from vigencia.model_output import ExtractionTally
from vigencia.prompts import parse_request
from vigencia.question_sets import QuestionSet, question_key, question_sets_of
from vigencia.stats import compare_paired, compare_paired_scores
from vigencia.store import open_graph, read_subject_facts, resolve_subject, store_timelines
from vigencia.timeline import facts_in_window
from vigencia.timeqa import Question, load_pages

SOURCE_BATCH = "test1"
BATCH = "test2"
API_BATCH = "test2-api"
# The same Gemma 4 26B-A4B weights served by the Gemini API at full precision, as build_batch.py's fallback.
API_MODEL_ID = "gemma-4-26b-a4b-it@gemini-api"
COMPARED_ARMS = ("G1", "A1k10", "A3k10", "A2k10", "A4", "A0")


def load_set(set_name: str) -> tuple[dict[str, object], QuestionSet, ReplyCache]:
    manifest = json.loads((WORK_DIR / "batches" / SOURCE_BATCH / "manifest.json").read_text(encoding="utf-8"))
    return manifest, question_sets_of(manifest)[set_name], ReplyCache(CACHE_DIR, str(manifest["model_id"]))


async def contexts_for(question_set: QuestionSet, cache: ReplyCache, model_id: str) -> dict[str, str | None]:
    """Each question's G1+ context, or None when G1 itself had no subject to read (answered without a call)."""

    def text_of(request: LlmRequest) -> str | None:
        reply = cache.successful(request.request_id(model_id))
        return reply.text if reply is not None else None

    pages = load_pages(question_set.page_pool())
    paragraphs = {p.paragraph_id: p for page in pages.values() for p in page.paragraphs}
    timelines = [
        build_page_timeline(pages[link], text_of, ExtractionTally(), question_set.part_chars)
        for link in question_set.pages
    ]
    namespace = f"vigencia-{BATCH}-{question_set.name}-{int(time.time())}"
    out: dict[str, str | None] = {}
    async with open_graph(namespace) as graph:
        await store_timelines(graph, timelines)
        for question in question_set.questions():
            parsed, _ = parse_question(question, text_of(parse_request(f"parse|{question.question_id}", question.text)))
            entity = await resolve_subject(graph, parsed.subject) if parsed is not None else ""
            if parsed is None or not entity.startswith("subject:"):
                out[question_key(question)] = None
                continue
            everything = await read_subject_facts(graph, entity)
            facts = [f for f in everything if f.relation_label == parsed.relation_label]
            chosen = facts_in_window(facts, parsed.window, POLICY)
            ordered = ordered_facts(chosen, facts, everything)
            out[question_key(question)] = graph_plus_context(parsed.subject, ordered, paragraphs) if ordered else None
    return out


def build(api: bool) -> None:
    manifest, _, _ = load_set("dev")
    model_id = str(manifest["model_id"])
    answer_model_id = API_MODEL_ID if api else model_id
    batch = API_BATCH if api else BATCH
    requests: list[LlmRequest] = []
    for set_name in ("test",) if api else ("dev", "test"):
        _, question_set, cache = load_set(set_name)
        contexts = asyncio.run(contexts_for(question_set, cache, model_id))
        by_question = {question_key(q): q for q in question_set.questions()}
        requests += [graph_plus_request(by_question[k], c) for k, c in contexts.items() if c is not None]
    out = WORK_DIR / "batches" / batch
    written = export_requests(requests, answer_model_id, out / "requests.jsonl")
    sets = manifest["sets"]
    if api:
        sets = {"test": cast(dict[str, object], sets)["test"]}
    new_manifest = {
        "batch": batch,
        "source_batch": SOURCE_BATCH,
        "model_id": answer_model_id,
        "sets": sets,
        "arms": [GRAPH_PLUS_ARM],
        "requests": written,
        "requests_by_arm": {GRAPH_PLUS_ARM: written},
        "embed_texts": 0,
    }
    (out / "manifest.json").write_text(json.dumps(new_manifest, indent=2) + "\n", encoding="utf-8")
    tokens = sum(len(r.prompt) for r in requests) // 4
    print(f"{written} G1+ requests, about {tokens:,} prompt tokens, in {out}")


def changed_answers(
    rows: list[ScoredAnswer], others: dict[str, dict[tuple[str, str], dict[str, Any]]]
) -> dict[str, object]:
    """G1+ against each first-run arm on the test.hard questions whose answer changed over time (the conflict set)."""
    mine = [r for r in rows if r.split == "test.hard" and r.in_conflict_set]
    if not mine:
        return {}
    em = round(100 * sum(r.exact for r in mine) / len(mine), 1)
    arms: dict[str, object] = {}
    for arm, by_key in others.items():
        theirs = [by_key[(r.split, r.question_id)] for r in mine]
        arms[arm] = {
            "em": round(100 * sum(int(t["exact"]) for t in theirs) / len(theirs), 1),
            **asdict(compare_paired([r.exact for r in mine], [t["exact"] for t in theirs])),
        }
    return {"questions": len(mine), "em": em, "arms": arms}


def score(set_name: str, api: bool) -> None:
    manifest, question_set, cache = load_set(set_name)
    model_id = str(manifest["model_id"])
    contexts = asyncio.run(contexts_for(question_set, cache, model_id))
    batch = API_BATCH if api else BATCH
    answer_model_id = API_MODEL_ID if api else model_id
    answers = ReplyCache(CACHE_DIR, answer_model_id) if api else cache
    questions: list[Question] = question_set.questions()
    stale = stale_by_key(questions)
    rows: list[ScoredAnswer] = []
    for question in questions:
        key = question_key(question)
        context = contexts[key]
        if context is None:
            text: str | None = NOT_ON_RECORD
        else:
            reply = answers.successful(graph_plus_request(question, context).request_id(answer_model_id))
            text = reply.text if reply is not None else None
        rows.append(score_answer(GRAPH_PLUS_ARM, question, text, stale[key]))
    source = EVIDENCE_DIR / SOURCE_BATCH / set_name
    others: dict[str, dict[tuple[str, str], dict[str, Any]]] = {
        arm: {(r["split"], r["question_id"]): r for r in map(json.loads, (source / f"{arm}.jsonl").open())}
        for arm in COMPARED_ARMS
        if (source / f"{arm}.jsonl").exists()
    }

    def paired(keep: Callable[[ScoredAnswer], bool]) -> dict[str, object]:
        mine = [r for r in rows if keep(r)]
        result: dict[str, object] = {}
        for arm, by_key in others.items():
            theirs = [by_key[(r.split, r.question_id)] for r in mine]
            result[f"G1plus_vs_{arm}"] = {
                **asdict(compare_paired([r.exact for r in mine], [t["exact"] for t in theirs])),
                "trust": asdict(compare_paired_scores([r.trust for r in mine], [t["trust"] for t in theirs])),
            }
        return result

    out = EVIDENCE_DIR / batch / set_name
    out.mkdir(parents=True, exist_ok=True)
    with (out / f"{GRAPH_PLUS_ARM}.jsonl").open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(as_record(row), ensure_ascii=False) + "\n")
    by_split: dict[str, dict[str, Any]] = {s: summarise([r for r in rows if r.split == s]) for s in question_set.splits}
    summary: dict[str, Any] = {
        "batch": batch,
        "source_batch": SOURCE_BATCH,
        "set": set_name,
        "model_id": answer_model_id,
        "questions": len(rows),
        "answered_without_a_call": sum(1 for c in contexts.values() if c is None),
        "arm": summarise(rows),
        "arm_by_split": by_split,
        "paired_vs_source_arms": paired(lambda _: True),
        "paired_vs_source_arms_by_split": {s: paired(lambda r, s=s: r.split == s) for s in question_set.splits},
        "changed_answers_test_hard": changed_answers(rows, others),
    }
    (out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary["arm"]), json.dumps({s: v["em"] for s, v in by_split.items()}))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("command", choices=("build", "score"))
    parser.add_argument("--set", dest="set_name", default="test")
    parser.add_argument("--backend", choices=("kaggle", "gemini-api"), default="kaggle")
    args = parser.parse_args()
    api = args.backend == "gemini-api"
    if api and args.set_name != "test":
        parser.error("the API fallback answers the test set only")
    if args.command == "build":
        build(api)
    else:
        score(args.set_name, api)


if __name__ == "__main__":
    main()
