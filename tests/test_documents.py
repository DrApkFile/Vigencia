from datetime import UTC, datetime

from pydantic import BaseModel
from selfgraph.models import Relation

from app.documents import (
    Document,
    DocumentSource,
    earlier_to_end,
    known_cut,
    newest_source,
    organisation_name,
    stated_year,
    tidy_extraction,
)
from vigencia.selfgraph_model import reply_json, selfgraph_prompt


class Out(BaseModel):
    names: list[str]


def test_reply_json_strips_a_fence_and_surrounding_text() -> None:
    assert Out.model_validate_json(reply_json('Here you go:\n```json\n{"names": ["Ann"]}\n```')).names == ["Ann"]


def test_reply_json_leaves_text_without_an_object_alone() -> None:
    assert reply_json("Not on record.") == "Not on record."


def test_selfgraph_prompt_carries_the_output_schema() -> None:
    prompt = selfgraph_prompt("system words", "user words", Out.model_json_schema())
    assert prompt.startswith("system words\n\nuser words")
    assert '"names"' in prompt


def test_stated_year_accepts_only_plain_years() -> None:
    assert stated_year("2006") == 2006
    assert stated_year(2013) == 2013
    assert stated_year("mid-2000s") is None
    assert stated_year(None) is None
    assert stated_year("0") is None


def test_known_cut_is_the_moment_a_later_source_was_added() -> None:
    first = DocumentSource("doc:a:1", "Profile", datetime(2026, 12, 14, 10, tzinfo=UTC))
    second = DocumentSource("doc:a:2", "Update", datetime(2026, 12, 14, 11, tzinfo=UTC))
    document = Document("a", "doc-a", "Profile", [first, second])
    assert known_cut(document, 2) == second.added_at
    assert known_cut(document, 1) is None
    assert known_cut(document, 3) is None
    assert known_cut(document, None) is None


def test_board_of_an_organisation_is_the_organisation() -> None:
    assert organisation_name("board of Zenith Health") == "Zenith Health"
    assert organisation_name("The Board of Directors of the Zenith Health") == "Zenith Health"
    assert organisation_name("Zenith Health") == "Zenith Health"
    assert organisation_name("Board of") == "Board of"
    assert organisation_name("Boardwalk Partners") == "Boardwalk Partners"


def test_an_extraction_names_and_types_each_organisation_one_way() -> None:
    data = {
        "entities": [
            {"type": "Company", "name": "the board of Acme", "aliases": ["board of Acme"]},
            {"type": "Thing", "name": "chair of Acme"},
            {"type": "Person", "name": "Maria"},
        ],
        "relations": [
            {
                "from_entity": "Maria",
                "type": "HELD_POSITION",
                "to_entity": "chair of Acme",
                "event_time": "2023-01-01",
                "properties": {"start": 2023, "end": 2023},
            },
            {
                "from_entity": "Maria",
                "type": "CHAIRED",
                "to_entity": "board of Acme",
                "event_time": "2020-01-01",
                "properties": {"start": 2020},
            },
        ],
    }
    assert tidy_extraction(data) == {
        "entities": [
            {"type": "Organization", "name": "Acme", "aliases": ["Acme"]},
            {"type": "Organization", "name": "Acme"},
            {"type": "Person", "name": "Maria"},
        ],
        "relations": [
            {
                "from_entity": "Maria",
                "type": "CHAIRED",
                "to_entity": "Acme",
                "event_time": None,
                "properties": {"end": 2023},
            },
            {
                "from_entity": "Maria",
                "type": "CHAIRED",
                "to_entity": "Acme",
                "event_time": "2020-01-01",
                "properties": {"start": 2020},
            },
        ],
    }


def test_a_fact_is_credited_to_its_newest_source_known_at_that_moment() -> None:
    first = DocumentSource("doc:d:1", "Profile", datetime(2026, 1, 1, tzinfo=UTC))
    update = DocumentSource("doc:d:2", "Update", datetime(2026, 1, 2, tzinfo=UTC))
    document = Document("d", "ns", "Profile", [first, update])
    both = {"doc:d:1", "doc:d:2"}
    assert newest_source(document, both, None) == "Update"
    assert newest_source(document, both, update.added_at) == "Profile"
    assert newest_source(document, {"doc:d:2"}, update.added_at) == ""


def _relation(rid: str, kind: str, start: int | None, props: dict[str, object]) -> Relation:
    return Relation(
        id=rid,
        revision=1,
        from_entity="maria",
        type=kind,
        to_entity="zenith",
        properties=props,  # pyright: ignore[reportArgumentType]
        event_time=datetime(start, 1, 1, tzinfo=UTC) if start else None,
        created_at=datetime(2026, 12, 14, tzinfo=UTC),
        is_current=True,
    )


def test_an_end_only_update_closes_the_earlier_fact_read_with_another_verb() -> None:
    chaired = _relation("r1", "CHAIRED", 2020, {"start": "2020"})
    stepped_down = _relation("r2", "HELD_POSITION", None, {"end": "2023"})
    later = _relation("r3", "CHAIRED", 2025, {"start": "2025"})
    assert earlier_to_end(stepped_down, [chaired, stepped_down, later]) == ["r1"]


def test_a_fact_with_a_start_closes_nothing() -> None:
    chaired = _relation("r1", "CHAIRED", 2020, {"start": "2020"})
    spell = _relation("r2", "HELD_POSITION", 2021, {"start": "2021", "end": "2023"})
    assert earlier_to_end(spell, [chaired]) == []
