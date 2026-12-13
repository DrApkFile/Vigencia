import json
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Final, Literal, cast

from vigencia.config import RAW_DATA_DIR

SplitName = Literal["test.hard", "human_test.hard", "dev.hard", "test.easy"]
SPLIT_FILES: Final[dict[SplitName, str]] = {
    "test.hard": "test.hard.json",
    "human_test.hard": "human_test.hard.json",
    "dev.hard": "dev.hard.json",
    "test.easy": "test.easy.json",
}
SPLIT_PAGE_POOLS: Final[dict[SplitName, SplitName]] = {
    "test.hard": "test.hard",
    "human_test.hard": "test.hard",
    "test.easy": "test.hard",
    "dev.hard": "dev.hard",
}


@dataclass(frozen=True)
class Paragraph:
    paragraph_id: str
    page_link: str
    title: str
    text: str


@dataclass(frozen=True)
class Page:
    link: str
    paragraphs: tuple[Paragraph, ...]

    @property
    def text(self) -> str:
        return "\n".join(paragraph.text.strip() for paragraph in self.paragraphs)


@dataclass(frozen=True)
class Question:
    question_id: str
    split: SplitName
    text: str
    targets: tuple[str, ...]
    page_link: str

    @property
    def answerable(self) -> bool:
        return any(target.strip() for target in self.targets)


def page_link_of(question_id: str) -> str:
    return question_id.split("#", 1)[0]


def _read_json_lines(path: Path) -> Iterator[dict[str, object]]:
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                yield json.loads(line)


def _require_str(record: dict[str, object], key: str) -> str:
    value = record[key]
    if not isinstance(value, str):
        raise TypeError(f"TimeQA field {key} is {type(value).__name__}, expected str")
    return value


def _require_str_list(record: dict[str, object], key: str) -> tuple[str, ...]:
    value = record[key]
    items = cast(list[object], value) if isinstance(value, list) else None
    strings = tuple(item for item in items or () if isinstance(item, str))
    if items is None or len(strings) != len(items):
        raise TypeError(f"TimeQA field {key} must be a list of strings")
    return strings


def load_questions(split: SplitName, raw_dir: Path = RAW_DATA_DIR) -> list[Question]:
    return [
        Question(
            question_id=_require_str(record, "idx"),
            split=split,
            text=_require_str(record, "question"),
            targets=_require_str_list(record, "targets"),
            page_link=page_link_of(_require_str(record, "idx")),
        )
        for record in _read_json_lines(raw_dir / SPLIT_FILES[split])
    ]


def _paragraphs_of(link: str, raw_paragraphs: object) -> tuple[Paragraph, ...]:
    if not isinstance(raw_paragraphs, list):
        raise TypeError(f"paragraphs of {link} must be a list")
    paragraphs: list[Paragraph] = []
    for position, item in enumerate(cast(list[object], raw_paragraphs)):
        if not isinstance(item, dict):
            raise TypeError(f"paragraph {position} of {link} must be an object")
        fields = cast(dict[str, object], item)
        paragraphs.append(
            Paragraph(
                paragraph_id=f"{link}#p{position}",
                page_link=link,
                title=str(fields.get("title", "")),
                text=str(fields.get("text", "")),
            )
        )
    return tuple(paragraphs)


def load_pages(split: SplitName, raw_dir: Path = RAW_DATA_DIR) -> dict[str, Page]:
    pages: dict[str, Page] = {}
    for record in _read_json_lines(raw_dir / SPLIT_FILES[SPLIT_PAGE_POOLS[split]]):
        link = page_link_of(_require_str(record, "idx"))
        if link not in pages:
            pages[link] = Page(link=link, paragraphs=_paragraphs_of(link, record["paragraphs"]))
    return pages
