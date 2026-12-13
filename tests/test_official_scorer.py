from vigencia.scoring import exact_and_f1


def test_not_on_record_scores_as_the_empty_answer_on_an_unanswerable_question() -> None:
    assert exact_and_f1("not on record", ("",)) == (1, 1.0)


def test_not_on_record_scores_zero_on_an_answerable_question() -> None:
    assert exact_and_f1("not on record", ("Port F.C",))[0] == 0


def test_any_one_of_several_gold_answers_gets_full_credit() -> None:
    assert exact_and_f1("Thailand national football team", ("Port F.C", "Thailand national football team"))[0] == 1


def test_punctuation_and_articles_are_normalised_by_the_official_scorer() -> None:
    assert exact_and_f1("Port FC", ("Port F.C",))[0] == 1
