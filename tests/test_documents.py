from datetime import UTC, datetime

from pydantic import BaseModel

from app.documents import Document, DocumentSource, known_cut, stated_year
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
