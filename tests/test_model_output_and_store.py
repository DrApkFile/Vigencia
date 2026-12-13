import json
from typing import cast

from vigencia.graph import PageTimeline, name_key
from vigencia.model_output import ExtractionTally, facts_from_extraction, parsed_question_from_model
from vigencia.store import page_payload, spells_as_facts
from vigencia.timeline import DatedFact
from vigencia.timeparse import month_index
from vigencia.timeqa import Paragraph

PARAGRAPH = Paragraph("/wiki/Ada#p0", "/wiki/Ada", "Ada", "Ada joined Barnsley in 2005 . She left in 2011 .")


def _fact(value: str, start: str, quote: str = "Ada joined Barnsley in 2005 .") -> dict[str, object]:
    return {
        "subject": "Ada",
        "relation": "sports_team",
        "value": value,
        "start": start,
        "end": None,
        "ongoing": False,
        "paragraph": 1,
        "quote": quote,
    }


def test_fact_with_quote_missing_from_its_paragraph_is_dropped() -> None:
    tally = ExtractionTally()
    reply = json.dumps({"facts": [_fact("Barnsley", "2005"), _fact("Hyde", "2013", "Ada joined Hyde in 2013 .")]})
    found = facts_from_extraction(reply, "part", {1: PARAGRAPH}, tally)
    assert found is not None
    assert [fact.value for fact in found.facts] == ["Barnsley"]
    assert tally.dropped["quote_not_in_paragraph"] == 1


def test_quote_matches_despite_tokenised_spacing_and_punctuation() -> None:
    tally = ExtractionTally()
    reply = json.dumps({"facts": [_fact("Barnsley", "2005", "...Ada joined Barnsley in 2005.")]})
    found = facts_from_extraction(reply, "part", {1: PARAGRAPH}, tally)
    assert found is not None
    assert [fact.value for fact in found.facts] == ["Barnsley"]


def test_quote_too_short_to_check_is_dropped() -> None:
    tally = ExtractionTally()
    reply = json.dumps({"facts": [_fact("Barnsley", "2005", "in 2005 .")]})
    found = facts_from_extraction(reply, "part", {1: PARAGRAPH}, tally)
    assert found is not None and found.facts == ()
    assert tally.dropped["quote_too_short"] == 1


def test_reply_cut_short_keeps_its_complete_facts() -> None:
    tally = ExtractionTally()
    whole = json.dumps(_fact("Barnsley", "2005"))
    cut = '{"facts":[' + whole + ',{"subject":"Ada","relation":"sports_te'
    found = facts_from_extraction(cut, "part", {1: PARAGRAPH}, tally)
    assert found is not None and len(found.facts) == 1
    assert tally.dropped["reply_cut_short_facts_salvaged"] == 1


def test_fact_without_any_date_is_dropped() -> None:
    tally = ExtractionTally()
    raw = _fact("Barnsley", "2005") | {"start": None}
    found = facts_from_extraction(json.dumps({"facts": [raw]}), "part", {1: PARAGRAPH}, tally)
    assert found is not None and not found.facts
    assert tally.dropped["undated"] == 1


def test_model_parse_is_refused_when_subject_is_not_in_the_question() -> None:
    reply = '```json\n{"subject": "Bob", "relation": "sports_team", "time_relation": "in", "time_start": "2010"}\n```'
    assert parsed_question_from_model(reply, "Which team did Ada play for in 2010?") is None


def test_model_parse_reads_a_fenced_reply() -> None:
    reply = '```json\n{"subject": "Ada", "relation": "sports_team", "time_relation": "in", "time_start": "2010"}\n```'
    parsed = parsed_question_from_model(reply, "Which team did Ada play for in 2010?")
    assert parsed is not None and parsed.subject == "Ada" and parsed.window.span.first == month_index(2010, 1)


def _dated(fact_id: str, value: str, start: int, end: int) -> DatedFact:
    return DatedFact(fact_id, "Ada", "sports_team", value, start, end, False, "/wiki/Ada#p0", "s")


def test_two_spells_at_one_team_become_one_relation_that_reads_back_as_two_facts() -> None:
    first = _dated("f1", "Barnsley", month_index(2005, 1), month_index(2011, 12))
    second = _dated("f2", "Barnsley", month_index(2014, 1), month_index(2015, 12))
    timeline = PageTimeline("/wiki/Ada", "Ada", {name_key("Ada")}, [first, second])
    payload = page_payload(timeline)
    assert len(payload.relations) == 1
    properties = cast(dict[str, object], payload.relations[0]["properties"])
    read_back = spells_as_facts("SPORTS_TEAM", properties["spells"])
    assert sorted(read_back, key=lambda fact: fact.fact_id) == [first, second]
