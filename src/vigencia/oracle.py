import json
from dataclasses import dataclass
from pathlib import Path

from vigencia.config import RAW_DATA_DIR
from vigencia.timeline import DatedFact
from vigencia.timeparse import MONTHS, month_index


@dataclass(frozen=True)
class TimelineSegment:
    start: int
    end: int
    values: tuple[str, ...]


def _annotation_month(text: str, *, is_end: bool) -> int | None:
    parts = text.strip().split()
    try:
        if len(parts) == 2 and parts[0].lower()[:3] in MONTHS:
            return month_index(int(parts[1]), MONTHS.index(parts[0].lower()[:3]) + 1)
        if len(parts) == 1:
            return month_index(int(parts[0]), 12 if is_end else 1)
    except ValueError:
        return None
    return None


def load_gold_timelines(annotation_file: str, raw_dir: Path = RAW_DATA_DIR) -> dict[str, tuple[TimelineSegment, ...]]:
    raw = json.loads((raw_dir / annotation_file).read_text(encoding="utf-8"))
    timelines: dict[str, tuple[TimelineSegment, ...]] = {}
    for entry in raw:
        segments: list[TimelineSegment] = []
        for (start_text, end_text), answers in entry["questions"]:
            start = _annotation_month(start_text, is_end=False)
            end = _annotation_month(end_text, is_end=True)
            if start is None or end is None:
                continue
            values = tuple(dict.fromkeys(answer["answer"] for answer in answers if answer["answer"].strip()))
            segments.append(TimelineSegment(start, max(start, end), values))
        timelines[entry["index"]] = tuple(segments)
    return timelines


def oracle_facts(timeline_key: str, segments: tuple[TimelineSegment, ...]) -> list[DatedFact]:
    return [
        DatedFact(
            fact_id=f"{timeline_key}#s{position}#{value_position}",
            subject=timeline_key,
            relation_label="gold",
            value=value,
            start=segment.start,
            end=segment.end,
            ongoing=False,
            source_paragraph_id="annotation",
            source_sentence="",
        )
        for position, segment in enumerate(segments)
        for value_position, value in enumerate(segment.values)
    ]
