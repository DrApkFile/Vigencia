import re
from dataclasses import dataclass
from typing import Final, Literal

MONTHS: Final = ("jan", "feb", "mar", "apr", "may", "jun", "jul", "aug", "sep", "oct", "nov", "dec")
DECADE_PART_YEARS: Final = {"early": (0, 3), "mid": (3, 6), "late": (6, 9)}

TimeRelation = Literal["in", "between", "before", "after"]

MONTH_YEAR = re.compile(r"^(?P<month>[A-Za-z]{3})[a-z]*\.?\s+(?P<year>\d{1,4})$")
YEAR = re.compile(r"^(?P<year>\d{1,4})$")
DECADE = re.compile(r"^(?:(?P<part>early|mid|late)\s+)?(?P<decade>\d{1,3}0)s$")


@dataclass(frozen=True, order=True)
class MonthSpan:
    first: int
    last: int

    def overlaps(self, other: "MonthSpan") -> bool:
        return self.first <= other.last and other.first <= self.last

    def overlap_months(self, other: "MonthSpan") -> int:
        return max(0, min(self.last, other.last) - max(self.first, other.first) + 1)


def month_index(year: int, month: int) -> int:
    return year * 12 + (month - 1)


def year_of(index: int) -> int:
    return index // 12


def describe_month(index: int) -> str:
    return f"{MONTHS[index % 12].title()} {year_of(index)}"


def parse_time_phrase(text: str) -> MonthSpan | None:
    cleaned = " ".join(text.strip().rstrip("?.").split())
    if match := MONTH_YEAR.match(cleaned):
        month_key = match["month"].lower()
        if month_key not in MONTHS:
            return None
        index = month_index(int(match["year"]), MONTHS.index(month_key) + 1)
        return MonthSpan(index, index)
    if match := YEAR.match(cleaned):
        year = int(match["year"])
        return MonthSpan(month_index(year, 1), month_index(year, 12))
    if match := DECADE.match(cleaned):
        decade = int(match["decade"])
        part = match["part"]
        first_offset, last_offset = DECADE_PART_YEARS[part] if part else (0, 9)
        return MonthSpan(month_index(decade + first_offset, 1), month_index(decade + last_offset, 12))
    return None


def parse_iso_month(text: str | None) -> int | None:
    if text is None:
        return None
    match = re.fullmatch(r"(?P<year>-?\d{1,4})(?:-(?P<month>\d{2}))?(?:-\d{2})?", text.strip())
    if match is None:
        return None
    month = int(match["month"]) if match["month"] else None
    if month is not None and not 1 <= month <= 12:
        return None
    return month_index(int(match["year"]), month or 1)


def parse_iso_end(text: str | None) -> int | None:
    first = parse_iso_month(text)
    if first is None or text is None:
        return None
    has_month = re.fullmatch(r"-?\d{1,4}", text.strip()) is None
    return first if has_month else first + 11
