"""Write one Kaggle batch: model requests, texts to embed and a manifest, all in seeded, reproducible order."""

import argparse
import json
from pathlib import Path

from vigencia.arms import BM25_DEPTHS, HYBRID_DEPTH, BaselineContexts
from vigencia.config import CACHE_DIR, SEED, WORK_DIR
from vigencia.contexts import numbered_page_part, page_parts
from vigencia.graph import PAGE_PART_CHARS, extraction_requests
from vigencia.llm.batch import KAGGLE_MODEL_ID, export_requests
from vigencia.llm.cache import ReplyCache
from vigencia.llm.requests import LlmRequest
from vigencia.prompts import extract_request, parse_request
from vigencia.question_parse import only_template_parse
from vigencia.question_sets import QuestionSet, question_key, question_sets_of
from vigencia.samples import DEV_GO_NO_GO_SIZE, whole_page_sample
from vigencia.timeqa import SplitName, load_pages, load_questions
from vigencia.vectors import Embeddings

DEV1_PAGE_PART_CHARS = 12_000  # dev1 was sent with 12K-char parts; later batches use graph.PAGE_PART_CHARS
EMBED_SPLITS: tuple[SplitName, ...] = ("dev.hard", "test.hard", "human_test.hard")


def dev_first_batch() -> tuple[list[LlmRequest], dict[str, object]]:
    questions = whole_page_sample(load_questions("dev.hard"), DEV_GO_NO_GO_SIZE)
    pages = load_pages("dev.hard")
    contexts = BaselineContexts.of(pages)
    requests: list[LlmRequest] = []
    for link in sorted({q.page_link for q in questions}):
        page = pages[link]
        for part_number, part in enumerate(page_parts(page, DEV1_PAGE_PART_CHARS), start=1):
            part_text = numbered_page_part(part)
            requests.append(extract_request(f"extract|{link}|{part_number}", contexts.titles[link], part_text))
    for question in questions:
        requests.append(parse_request(f"parse|{question.question_id}", question.text))
    for question in questions:
        requests.extend(contexts.requests_for(question).values())
    manifest: dict[str, object] = {
        "batch": "dev1",
        "seed": SEED,
        "model_id": KAGGLE_MODEL_ID,
        "questions": [q.question_id for q in questions],
        "pages": sorted({q.page_link for q in questions}),
        "page_part_chars": DEV1_PAGE_PART_CHARS,
        "bm25_depths": list(BM25_DEPTHS),
    }
    return requests, manifest


TEST_SPLITS: tuple[SplitName, ...] = ("test.hard", "human_test.hard")
TEST_MINIMUM_QUESTIONS = 1000  # test.hard questions; set from the Kaggle dev speed (513 prompt tokens a second)
# A backup batch, built before any test answer existed, in case Kaggle's GPU queue leaves too little time for
# test1. Same seed-1337 page order, so its pages are the first pages of test1 (decision log, 13 Dec 20:00).
TEST_SMALL_MINIMUM_QUESTIONS = 500
# The same Gemma 4 26B-A4B weights served by the Gemini API, at full precision. Only used for a test batch
# when Kaggle's GPU queue leaves no time for the Kaggle run (decision log, 13 Dec 23:15).
API_MODEL_ID = "gemma-4-26b-a4b-it@gemini-api"
TEST_ARMS: tuple[str, ...] = ("A0", "A1k10", "A2k10", "A3k10", "A4")


def set_requests(question_set: QuestionSet, embeddings: Embeddings, arms: tuple[str, ...]) -> list[LlmRequest]:
    """Extraction for the set's pages, a model parse only where the templates fail, and the named baseline arms.

    As on dev, retrieval searches every page in the split's pool, not only the sampled pages.
    """
    pages = load_pages(question_set.page_pool())
    questions = question_set.questions()
    requests = [
        request
        for link in question_set.pages
        for request, _ in extraction_requests(pages[link], question_set.part_chars)
    ]
    requests += [
        parse_request(f"parse|{q.question_id}", q.text) for q in questions if only_template_parse(q.text) is None
    ]
    contexts = BaselineContexts.of(pages, embeddings)
    by_arm: dict[str, list[LlmRequest]] = {}
    for question in questions:
        for arm, request in contexts.requests_for(question).items():
            if arm in arms:
                by_arm.setdefault(arm, []).append(request)
    for arm in sorted(by_arm):
        requests += by_arm[arm]
    return requests


def test_first_batch(
    embeddings_from: str,
    batch: str = "test1",
    minimum: int = TEST_MINIMUM_QUESTIONS,
    model_id: str = KAGGLE_MODEL_ID,
    with_dev: bool = True,
) -> tuple[list[LlmRequest], dict[str, object]]:
    """A seeded whole-page sample of the test pages, plus the dev slice again, both at the 6K page parts.

    Dev gets the same page parts and arms as test, so the dev numbers describe the setting test runs in.
    """
    embeddings = Embeddings.load(WORK_DIR / "kaggle" / embeddings_from)
    dev = question_sets_of(json.loads((WORK_DIR / "batches" / "dev1" / "manifest.json").read_text(encoding="utf-8")))[
        "dev"
    ]
    dev = QuestionSet("dev", dev.splits, dev.question_keys, dev.pages, PAGE_PART_CHARS)
    sampled = whole_page_sample(load_questions("test.hard"), minimum)
    links = {q.page_link for q in sampled}
    test_questions = [q for split in TEST_SPLITS for q in load_questions(split) if q.page_link in links]
    test = QuestionSet(
        name="test",
        splits=TEST_SPLITS,
        question_keys=tuple(question_key(q) for q in test_questions),
        pages=tuple(sorted(links)),
        part_chars=PAGE_PART_CHARS,
    )
    cache = ReplyCache(CACHE_DIR, model_id)
    requests = [
        request
        for question_set in ((dev, test) if with_dev else (test,))
        for request in set_requests(question_set, embeddings, TEST_ARMS)
        if cache.successful(request.request_id(model_id)) is None
    ]
    manifest: dict[str, object] = {
        "batch": batch,
        "seed": SEED,
        "model_id": model_id,
        "embeddings_from": embeddings_from,
        "sets": {"dev": dev.as_manifest(), "test": test.as_manifest()},
        "arms": list(TEST_ARMS),
        "test_minimum_questions": minimum,
        "hybrid_depth": HYBRID_DEPTH,
    }
    return requests, manifest


def write_embed_texts(path: Path) -> int:
    written = 0
    with path.open("w", encoding="utf-8") as handle:
        for pool in ("dev.hard", "test.hard"):
            for page in load_pages(pool).values():
                for paragraph in page.paragraphs:
                    if paragraph.text.strip():
                        record = {"id": paragraph.paragraph_id, "kind": "passage", "text": paragraph.text.strip()}
                        handle.write(json.dumps(record, ensure_ascii=False) + "\n")
                        written += 1
        for split in EMBED_SPLITS:
            for question in load_questions(split):
                record = {"id": f"{split}|{question.question_id}", "kind": "query", "text": question.text}
                handle.write(json.dumps(record, ensure_ascii=False) + "\n")
                written += 1
    return written


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--batch", choices=("dev1", "test1", "test1s"), default="dev1")
    parser.add_argument("--embeddings-from", default="dev1", help="the batch whose returned vectors to search")
    parser.add_argument("--out", type=Path)
    parser.add_argument(
        "--backend",
        choices=("kaggle", "gemini-api"),
        default="kaggle",
        help="gemini-api builds the test set alone, for the same model served by the Gemini API",
    )
    args = parser.parse_args()
    api = args.backend == "gemini-api"
    if api and args.batch == "dev1":
        parser.error("the API fallback is for a test batch only")
    model_id = API_MODEL_ID if api else KAGGLE_MODEL_ID
    batch = f"{args.batch}-api" if api else args.batch
    out: Path = args.out or WORK_DIR / "batches" / batch
    out.mkdir(parents=True, exist_ok=True)
    if args.batch == "dev1":
        requests, manifest = dev_first_batch()
        embedded = write_embed_texts(out / "embed_texts.jsonl")
    elif args.batch == "test1s":
        requests, manifest = test_first_batch(
            args.embeddings_from, batch, TEST_SMALL_MINIMUM_QUESTIONS, model_id, with_dev=not api
        )
        embedded = 0
    else:
        requests, manifest = test_first_batch(
            args.embeddings_from, batch, TEST_MINIMUM_QUESTIONS, model_id, with_dev=not api
        )
        embedded = 0
    written = export_requests(requests, model_id, out / "requests.jsonl")
    kinds: dict[str, int] = {}
    for request in requests:
        arm = request.label.split("|", 1)[0]
        kinds[arm] = kinds.get(arm, 0) + 1
    manifest |= {"requests": written, "requests_by_arm": kinds, "embed_texts": embedded}
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    prompt_chars = sum(len(r.prompt) for r in requests)
    print(f"{written} requests ({kinds}), about {prompt_chars // 4:,} prompt tokens; {embedded} texts to embed")


if __name__ == "__main__":
    main()
