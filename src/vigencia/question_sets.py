"""The question sets a batch was built for, read back from its manifest so scoring sees exactly what was sent."""

from dataclasses import dataclass
from typing import Final, cast, get_args

from vigencia.timeqa import SPLIT_PAGE_POOLS, Question, SplitName, load_questions

KEY_SEPARATOR: Final = "|"


def question_key(question: Question) -> str:
    """Test and human-test questions share ids, so a question is named by its split and id together."""
    return f"{question.split}{KEY_SEPARATOR}{question.question_id}"


@dataclass(frozen=True)
class QuestionSet:
    name: str
    splits: tuple[SplitName, ...]
    question_keys: tuple[str, ...]
    pages: tuple[str, ...]
    part_chars: int

    def questions(self) -> list[Question]:
        wanted = set(self.question_keys)
        chosen = [q for split in self.splits for q in load_questions(split) if question_key(q) in wanted]
        if len(chosen) != len(wanted):
            raise ValueError(f"set {self.name}: manifest names {len(wanted)} questions, found {len(chosen)}")
        return chosen

    def page_pool(self) -> SplitName:
        pools: set[SplitName] = {SPLIT_PAGE_POOLS[split] for split in self.splits}
        if len(pools) != 1:
            raise ValueError(f"set {self.name} spans page pools {sorted(pools)}")
        (pool,) = pools
        return pool

    def as_manifest(self) -> dict[str, object]:
        return {
            "splits": list(self.splits),
            "question_keys": list(self.question_keys),
            "pages": list(self.pages),
            "part_chars": self.part_chars,
        }


def _split_name(value: object) -> SplitName:
    if value not in get_args(SplitName):
        raise ValueError(f"unknown split {value!r}")
    return cast(SplitName, value)


def _strings(value: object) -> tuple[str, ...]:
    if not isinstance(value, list):
        raise ValueError("expected a list")
    return tuple(str(item) for item in cast(list[object], value))


def question_sets_of(manifest: dict[str, object]) -> dict[str, QuestionSet]:
    """dev1's manifest predates sets: it named dev.hard question ids and one page-part size."""
    raw_sets = manifest.get("sets")
    if raw_sets is None:
        return {
            "dev": QuestionSet(
                name="dev",
                splits=("dev.hard",),
                question_keys=tuple(f"dev.hard{KEY_SEPARATOR}{qid}" for qid in _strings(manifest["questions"])),
                pages=_strings(manifest["pages"]),
                part_chars=int(cast(int, manifest["page_part_chars"])),
            )
        }
    sets: dict[str, QuestionSet] = {}
    for name, raw in cast(dict[str, dict[str, object]], raw_sets).items():
        sets[name] = QuestionSet(
            name=name,
            splits=tuple(_split_name(split) for split in _strings(raw["splits"])),
            question_keys=_strings(raw["question_keys"]),
            pages=_strings(raw["pages"]),
            part_chars=int(cast(int, raw["part_chars"])),
        )
    return sets
