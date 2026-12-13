import numpy as np

from vigencia.question_sets import question_key, question_sets_of
from vigencia.retrieval import Hit
from vigencia.timeqa import Question
from vigencia.vectors import Embeddings, VectorIndex, reciprocal_rank_fusion


def _embeddings(vectors: dict[str, list[float]]) -> Embeddings:
    ids = list(vectors)
    return Embeddings(rows={text_id: row for row, text_id in enumerate(ids)}, matrix=np.array(list(vectors.values())))


def test_vector_search_returns_nearest_first_and_breaks_ties_by_document_order() -> None:
    embeddings = _embeddings({"a": [1.0, 0.0], "b": [0.0, 1.0], "c": [1.0, 0.0], "q": [1.0, 0.0]})
    hits = VectorIndex(["a", "b", "c"], embeddings).search(embeddings.vector("q"), 3)
    assert [hit.doc_id for hit in hits] == ["a", "c", "b"]


def test_a_text_that_was_never_embedded_fails_loudly() -> None:
    embeddings = _embeddings({"a": [1.0, 0.0]})
    try:
        embeddings.vector("missing")
    except KeyError:
        return
    raise AssertionError("a missing embedding must not pass silently")


def test_rank_fusion_puts_a_passage_both_retrievers_found_above_one_only_found_once() -> None:
    bm25 = [Hit("x", 9.0), Hit("shared", 5.0)]
    dense = [Hit("y", 0.9), Hit("shared", 0.8)]
    fused = reciprocal_rank_fusion([bm25, dense], 3)
    assert fused[0].doc_id == "shared"
    assert [hit.doc_id for hit in fused[1:]] == ["x", "y"]


def test_human_and_machine_test_questions_with_the_same_id_get_different_keys() -> None:
    machine = Question("/wiki/A#P54#0", "test.hard", "Which team did A play for in 2001?", ("B",), "/wiki/A")
    human = Question("/wiki/A#P54#0", "human_test.hard", "In 2001, A played for which team?", ("B",), "/wiki/A")
    assert question_key(machine) != question_key(human)


def test_the_first_dev_manifest_reads_back_as_a_dev_set_with_its_own_page_part_size() -> None:
    manifest: dict[str, object] = {"questions": ["/wiki/A#P54#0"], "pages": ["/wiki/A"], "page_part_chars": 12000}
    dev = question_sets_of(manifest)["dev"]
    assert dev.splits == ("dev.hard",)
    assert dev.question_keys == ("dev.hard|/wiki/A#P54#0",)
    assert dev.part_chars == 12000
