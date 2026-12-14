"""Write the site's preloaded data: each page's checked timeline, and the benchmark answers on its questions.

The site loads this file into HydraDB at start, so browsing and asking about these people needs no model call.
"""

import argparse
import json
from dataclasses import asdict
from pathlib import Path

from vigencia.config import CACHE_DIR, EVIDENCE_DIR, WORK_DIR
from vigencia.graph import build_page_timeline
from vigencia.llm.cache import ReplyCache
from vigencia.llm.requests import LlmRequest
from vigencia.model_output import ExtractionTally
from vigencia.question_sets import question_key, question_sets_of
from vigencia.timeqa import load_pages

SNAPSHOT = Path(__file__).resolve().parent.parent / "app" / "data" / "snapshot.json"
SHOWN_ARMS = ("G1", "A4", "A3k10", "A1k10", "A2k10", "A0")


def evidence_by_key(batch: str, set_name: str) -> dict[str, dict[str, dict[str, object]]]:
    """Each arm's answer and the official scorer's exact-match verdict on it, by question key."""
    by_key: dict[str, dict[str, dict[str, object]]] = {}
    folder = EVIDENCE_DIR / batch / set_name
    for arm in SHOWN_ARMS:
        path = folder / f"{arm}.jsonl"
        if not path.exists():
            continue
        for line in path.read_text(encoding="utf-8").splitlines():
            record = json.loads(line)
            by_key.setdefault(f"{record['split']}|{record['question_id']}", {})[arm] = {
                "said": str(record["prediction"]),
                "exact": bool(record["exact"]),
            }
    return by_key


def results_of(batch: str, set_name: str) -> dict[str, object] | None:
    """One run's scores for the site: test.hard when the run has it, plus the changed-answer and cost files."""
    run_dir = EVIDENCE_DIR / batch / set_name
    summary_path = run_dir / "summary.json"
    if not summary_path.exists():
        return None
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    by_split = summary.get("arms_by_split", {})
    split = "test.hard" if "test.hard" in by_split else None
    arms = by_split[split] if split else summary["arms"]
    result: dict[str, object] = {
        "questions": next(iter(arms.values()))["questions"],
        "all_questions": summary["questions"],
        "split": split,
        "arms": arms,
    }
    native = EVIDENCE_DIR / "native1" / set_name / "summary.json"
    if native.exists():
        native_summary = json.loads(native.read_text(encoding="utf-8"))
        native_arms = native_summary.get("arm_by_split", {})
        native_arm = native_arms.get(split) if split else native_summary.get("arm")
        if native_arm:
            arms["G1sg"] = native_arm
    second = EVIDENCE_DIR / "test2" / set_name / "summary.json"
    if batch == "test1" and second.exists():  # the second run answers from test1's graph, so it sits next to test1 only
        second_summary = json.loads(second.read_text(encoding="utf-8"))
        second_arm = second_summary.get("arm_by_split", {}).get(split) if split else second_summary.get("arm")
        if second_arm:
            arms["G1plus"] = second_arm
    for name in ("changed_answers", "cost_latency"):
        path = run_dir / f"{name}.json"
        if path.exists():
            result[name] = json.loads(path.read_text(encoding="utf-8"))
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("sets", nargs="+", help="batch:set pairs, for example dev1:dev test1:test")
    parser.add_argument(
        "--results-only",
        nargs="*",
        default=[],
        help="batch:set pairs whose scores are shown but whose people are not loaded, to keep the site under 0.5 GB",
    )
    parser.add_argument(
        "--refresh-results",
        action="store_true",
        help="rewrite only the scores in the existing snapshot, keeping its people and questions",
    )
    args = parser.parse_args()
    if args.refresh_results:
        snapshot = json.loads(SNAPSHOT.read_text(encoding="utf-8"))
        pairs = [*args.results_only, *args.sets]
        snapshot["results"] = {pair: r for pair in pairs if (r := results_of(*pair.split(":"))) is not None}
        SNAPSHOT.write_text(json.dumps(snapshot, ensure_ascii=False) + "\n", encoding="utf-8")
        print("results refreshed:", list(snapshot["results"]))
        return
    pages_out: dict[str, dict[str, object]] = {}
    questions_out: dict[str, list[dict[str, object]]] = {}
    results: dict[str, object] = {}
    for pair in [*args.results_only, *args.sets]:
        batch, set_name = pair.split(":")
        run_results = results_of(batch, set_name)
        if run_results is not None:
            results[pair] = run_results
        if args.refresh_results:
            continue
        if pair not in args.sets:
            continue
        manifest = json.loads((WORK_DIR / "batches" / batch / "manifest.json").read_text(encoding="utf-8"))
        question_set = question_sets_of(manifest)[set_name]
        cache = ReplyCache(CACHE_DIR, str(manifest["model_id"]))

        def text_of(
            request: LlmRequest, cache: ReplyCache = cache, model_id: str = str(manifest["model_id"])
        ) -> str | None:
            reply = cache.successful(request.request_id(model_id))
            return reply.text if reply is not None else None

        pages = load_pages(question_set.page_pool())
        for link in question_set.pages:
            timeline = build_page_timeline(pages[link], text_of, ExtractionTally(), question_set.part_chars)
            pages_out[link] = {
                "link": link,
                "title": timeline.title,
                "names": sorted(timeline.names),
                "facts": [asdict(fact) for fact in timeline.facts],
            }
        answers = evidence_by_key(batch, set_name)
        for question in question_set.questions():
            key = question_key(question)
            questions_out.setdefault(question.page_link, []).append(
                {
                    "split": question.split,
                    "question": question.text,
                    "gold": [target for target in question.targets if target.strip()],
                    "answers": answers.get(key, {}),
                    "batch": batch,
                }
            )
    SNAPSHOT.parent.mkdir(parents=True, exist_ok=True)
    SNAPSHOT.write_text(
        json.dumps(
            {"pages": list(pages_out.values()), "benchmark": questions_out, "results": results}, ensure_ascii=False
        )
        + "\n",
        encoding="utf-8",
    )
    facts = sum(len(page["facts"]) for page in pages_out.values())  # type: ignore[arg-type]
    print(f"{len(pages_out)} pages, {facts} facts, {sum(map(len, questions_out.values()))} benchmark questions")


if __name__ == "__main__":
    main()
