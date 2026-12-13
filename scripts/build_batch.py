"""Write one Kaggle batch: model requests, texts to embed and a manifest, all in seeded, reproducible order."""

import argparse
import json
from pathlib import Path

from vigencia.arms import BM25_DEPTHS, BaselineContexts
from vigencia.config import SEED, WORK_DIR
from vigencia.contexts import numbered_page_part, page_parts
from vigencia.llm.batch import KAGGLE_MODEL_ID, export_requests
from vigencia.llm.requests import LlmRequest
from vigencia.prompts import extract_request, parse_request
from vigencia.samples import DEV_GO_NO_GO_SIZE, whole_page_sample
from vigencia.timeqa import SplitName, load_pages, load_questions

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
    parser.add_argument("--out", type=Path, default=WORK_DIR / "batches" / "dev1")
    args = parser.parse_args()
    out: Path = args.out
    out.mkdir(parents=True, exist_ok=True)
    requests, manifest = dev_first_batch()
    written = export_requests(requests, KAGGLE_MODEL_ID, out / "requests.jsonl")
    embedded = write_embed_texts(out / "embed_texts.jsonl")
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
