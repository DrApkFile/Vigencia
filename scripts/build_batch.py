"""Write one Kaggle batch: model requests, texts to embed and a manifest, all in seeded, reproducible order."""

import argparse
import json
from pathlib import Path

from vigencia.config import SEED, WORK_DIR
from vigencia.contexts import numbered_page_part, page_parts, page_title, paragraphs_context, whole_page_context
from vigencia.llm.batch import KAGGLE_MODEL_ID, export_requests
from vigencia.llm.requests import LlmRequest
from vigencia.prompts import NO_CONTEXT, answer_request, extract_request, parse_request
from vigencia.retrieval import Bm25Index
from vigencia.samples import DEV_GO_NO_GO_SIZE, whole_page_sample
from vigencia.timeqa import SplitName, load_pages, load_questions

DEV1_PAGE_PART_CHARS = 12_000  # dev1 was sent with 12K-char parts; later batches use graph.PAGE_PART_CHARS
BM25_DEPTHS = (5, 10, 20)
EMBED_SPLITS: tuple[SplitName, ...] = ("dev.hard", "test.hard", "human_test.hard")


def dev_first_batch() -> tuple[list[LlmRequest], dict[str, object]]:
    questions = whole_page_sample(load_questions("dev.hard"), DEV_GO_NO_GO_SIZE)
    pages = load_pages("dev.hard")
    titles = {link: page_title(page) for link, page in pages.items()}
    paragraph_by_id = {p.paragraph_id: p for page in pages.values() for p in page.paragraphs}
    paragraph_index = Bm25Index([(p.paragraph_id, p.text) for p in paragraph_by_id.values()])
    page_index = Bm25Index([(link, titles[link] + "\n" + page.text) for link, page in pages.items()])

    requests: list[LlmRequest] = []
    for link in sorted({q.page_link for q in questions}):
        page = pages[link]
        for part_number, part in enumerate(page_parts(page, DEV1_PAGE_PART_CHARS), start=1):
            requests.append(extract_request(f"extract|{link}|{part_number}", titles[link], numbered_page_part(part)))
    for question in questions:
        requests.append(parse_request(f"parse|{question.question_id}", question.text))
    for question in questions:
        qid = question.question_id
        requests.append(answer_request(f"A0|{qid}", question.text, NO_CONTEXT))
        hits = paragraph_index.search(question.text, max(BM25_DEPTHS))
        for depth in BM25_DEPTHS:
            chosen = [paragraph_by_id[hit.doc_id] for hit in hits[:depth]]
            requests.append(answer_request(f"A2k{depth}|{qid}", question.text, paragraphs_context(chosen, titles)))
        top_page = page_index.search(question.text, 1)
        if top_page:
            requests.append(answer_request(f"A4|{qid}", question.text, whole_page_context(pages[top_page[0].doc_id])))
        requests.append(answer_request(f"A5|{qid}", question.text, whole_page_context(pages[question.page_link])))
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
