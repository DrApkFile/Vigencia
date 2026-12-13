from vigencia.metrics import score_answer, summarise, trust_points
from vigencia.stats import compare_paired, compare_paired_scores, mcnemar_exact_p
from vigencia.timeqa import Question


def _question(targets: tuple[str, ...]) -> Question:
    return Question("/wiki/Ada#P54#0", "dev.hard", "Which team did Ada play for in 2010?", targets, "/wiki/Ada")


def test_wrong_answer_costs_more_trust_than_abstaining() -> None:
    assert trust_points(answerable=True, exact=False, abstained=True) == 0
    assert trust_points(answerable=True, exact=False, abstained=False) == -1
    assert trust_points(answerable=False, exact=True, abstained=True) == 1


def test_not_on_record_scores_as_exact_on_an_unanswerable_question() -> None:
    scored = score_answer("G1", _question(("",)), "not on record", frozenset())
    assert scored.exact == 1 and scored.abstained and scored.trust == 1


def test_wrong_period_answer_counts_as_stale() -> None:
    scored = score_answer("A1", _question(("Barnsley",)), "Hyde", frozenset({"hyde"}))
    assert scored.stale and scored.in_conflict_set and scored.exact == 0


def test_missing_reply_is_flagged_and_scored_wrong() -> None:
    scored = score_answer("A1", _question(("",)), None, frozenset())
    assert scored.missing_reply and scored.exact == 0
    assert summarise([scored])["missing_replies"] == 1


def test_paired_comparison_reports_the_difference_and_discordant_counts() -> None:
    result = compare_paired([1, 1, 1, 0], [1, 0, 0, 0], resamples=200)
    assert result.em_difference == 50.0 and result.only_first_right == 2 and result.only_second_right == 0


def test_mcnemar_is_one_when_there_are_no_discordant_pairs() -> None:
    assert mcnemar_exact_p(0, 0) == 1.0


def test_trust_difference_counts_a_wrong_answer_against_an_abstention_as_one_point() -> None:
    # first abstains (0) where second answers wrongly (-1); first answers rightly (+1) where second abstains (0)
    result = compare_paired_scores([0, 1, 0, 0], [-1, 0, 0, 0], resamples=200)
    assert result.difference == 50.0
    assert result.ci_low <= result.difference <= result.ci_high


def test_trust_difference_is_zero_with_a_zero_width_interval_for_identical_scores() -> None:
    result = compare_paired_scores([1, -1, 0], [1, -1, 0], resamples=200)
    assert (result.difference, result.ci_low, result.ci_high) == (0.0, 0.0, 0.0)
