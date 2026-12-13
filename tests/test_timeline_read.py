from vigencia.question_parse import TimeWindow, only_template_parse
from vigencia.timeline import DatedFact, ReadPolicy, facts_in_window, shuffled_dates
from vigencia.timeparse import MonthSpan, TimeRelation, month_index


def fact(value: str, start: int | None, end: int | None, *, ongoing: bool = False) -> DatedFact:
    return DatedFact(value, "Ada", "sports_team", value, start, end, ongoing, "p0", "")


def year_fact(value: str, first_year: int, last_year: int) -> DatedFact:
    return fact(value, month_index(first_year, 1), month_index(last_year, 12))


def window(relation: TimeRelation, first: int, last: int | None = None) -> TimeWindow:
    return TimeWindow(relation, MonthSpan(first, last if last is not None else first))


def test_a_month_inside_one_fact_reads_that_fact() -> None:
    facts = [year_fact("Barnsley", 2005, 2011), year_fact("Hyde", 2013, 2014)]
    chosen = facts_in_window(facts, window("in", month_index(2008, 8)), ReadPolicy())
    assert [c.fact.value for c in chosen] == ["Barnsley"]


def test_a_month_in_a_shared_boundary_year_prefers_the_fact_that_started_then() -> None:
    facts = [year_fact("Alkmaar", 1998, 2000), year_fact("West Bromwich Albion", 2000, 2003)]
    chosen = facts_in_window(facts, window("in", month_index(2000, 6)), ReadPolicy())
    assert chosen[0].fact.value == "West Bromwich Albion"


def test_a_window_in_a_gap_between_facts_reads_nothing() -> None:
    facts = [year_fact("Santa Cruz", 1969, 1975), year_fact("Santa Cruz", 1977, 1979)]
    assert facts_in_window(facts, window("between", month_index(1976, 3), month_index(1976, 9)), ReadPolicy()) == []


def test_a_fact_that_ended_before_the_window_is_not_read() -> None:
    facts = [year_fact("Port F.C", 1985, 1989)]
    assert facts_in_window(facts, window("in", month_index(1995, 1)), ReadPolicy()) == []


def test_after_prefers_the_fact_that_started_latest_while_containing_the_time() -> None:
    facts = [year_fact("NYPL", 2007, 2010), year_fact("Sloan Foundation", 2010, 2011)]
    chosen = facts_in_window(facts, window("after", month_index(2010, 3)), ReadPolicy())
    assert chosen[0].fact.value == "Sloan Foundation"


def test_before_reads_the_most_recent_fact_that_started_earlier() -> None:
    facts = [year_fact("A", 1980, 1984), year_fact("B", 1985, 1990), year_fact("C", 1995, 1999)]
    chosen = facts_in_window(facts, window("before", month_index(1992, 1)), ReadPolicy())
    assert chosen[0].fact.value == "B"


def test_an_undated_fact_is_never_read() -> None:
    assert facts_in_window([fact("X", None, None)], window("in", month_index(2000, 1)), ReadPolicy()) == []


def test_an_ongoing_fact_covers_later_years() -> None:
    facts = [fact("Senate", month_index(2010, 1), None, ongoing=True)]
    assert facts_in_window(facts, window("in", month_index(2030, 1)), ReadPolicy())[0].fact.value == "Senate"


def test_shuffling_dates_keeps_values_and_moves_only_dates() -> None:
    facts = [year_fact("A", 1980, 1984), year_fact("B", 1990, 1994)]
    shuffled = shuffled_dates(facts, [1, 0])
    assert [f.value for f in shuffled] == ["A", "B"]
    assert (shuffled[0].start, shuffled[1].start) == (facts[1].start, facts[0].start)


def test_the_template_parser_reads_subject_relation_and_window() -> None:
    parsed = only_template_parse("Which team did Attaphol Buspakom play for between Apr 1987 and Nov 1988?")
    assert parsed is not None
    assert (parsed.subject, parsed.relation_label, parsed.window.relation) == (
        "Attaphol Buspakom",
        "sports_team",
        "between",
    )
    assert parsed.window.span == MonthSpan(month_index(1987, 4), month_index(1988, 11))


def test_the_most_specific_template_wins_when_two_match() -> None:
    parsed = only_template_parse("What was the name of the employer Bob Filner work for before Oct 1975?")
    assert parsed is not None
    assert (parsed.subject, parsed.relation_label) == ("Bob Filner", "employer")
