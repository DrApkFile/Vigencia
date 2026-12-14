"""Per-question scoring and per-arm summaries: official EM/F1, trust score, abstention and stale answers."""

from collections.abc import Sequence
from dataclasses import asdict, dataclass
from typing import Final

from vigencia.config import NOT_ON_RECORD
from vigencia.oracle import load_gold_timelines
from vigencia.scoring import exact_and_f1, normalize, prediction_for_scorer
from vigencia.timeqa import Question, SplitName

# The human rewordings share their timeline ids with test.hard, and human_annotated_test.json stores
# [question, answers] pairs with no dates, so their timelines are read from annotated_test.json.
ANNOTATION_FILES: Final[dict[SplitName, str]] = {
    "dev.hard": "annotated_dev.json",
    "test.hard": "annotated_test.json",
    "human_test.hard": "annotated_test.json",
}


def timeline_key(question_id: str) -> str:
    return question_id.rsplit("#", 1)[0]


def stale_values_by_question(split: SplitName, questions: Sequence[Question]) -> dict[str, frozenset[str]]:
    """Normalised values that hold on the same timeline at some other time: the wrong-period answers."""
    timelines = load_gold_timelines(ANNOTATION_FILES[split])
    stale: dict[str, frozenset[str]] = {}
    for question in questions:
        values = {
            normalize(v) for segment in timelines.get(timeline_key(question.question_id), ()) for v in segment.values
        }
        targets = {normalize(t) for t in question.targets if t.strip()}
        stale[question.question_id] = frozenset(values - targets - {""})
    return stale


@dataclass(frozen=True)
class ScoredAnswer:
    split: str
    question_id: str
    arm: str
    prediction: str
    exact: int
    f1: float
    answerable: bool
    abstained: bool
    trust: int
    stale: bool
    in_conflict_set: bool
    missing_reply: bool


def trust_points(answerable: bool, exact: bool, abstained: bool) -> int:
    """+1 right (or abstained on an unanswerable question), 0 abstained on an answerable one, -1 wrong."""
    if not answerable:
        return 1 if abstained else -1
    if exact:
        return 1
    return 0 if abstained else -1


def score_answer(arm: str, question: Question, prediction: str | None, stale_values: frozenset[str]) -> ScoredAnswer:
    """A missing reply scores as wrong and is flagged, so an incomplete arm can never look better."""
    missing = prediction is None
    answer = (prediction or "").strip()
    abstained = not missing and normalize(answer) == normalize(NOT_ON_RECORD)
    exact, f1 = (0, 0.0) if missing else exact_and_f1(prediction_for_scorer(answer), question.targets)
    trust = trust_points(question.answerable, bool(exact), abstained)
    return ScoredAnswer(
        split=question.split,
        question_id=question.question_id,
        arm=arm,
        prediction=answer,
        exact=exact,
        f1=f1,
        answerable=question.answerable,
        abstained=abstained,
        trust=trust,
        stale=bool(stale_values) and not abstained and normalize(answer) in stale_values,
        in_conflict_set=question.answerable and bool(stale_values),
        missing_reply=missing,
    )


def _share(part: int, whole: int) -> float | None:
    return round(100 * part / whole, 2) if whole else None


def summarise(scored: Sequence[ScoredAnswer]) -> dict[str, object]:
    answerable = [s for s in scored if s.answerable]
    unanswerable = [s for s in scored if not s.answerable]
    conflict = [s for s in scored if s.in_conflict_set]
    abstained = [s for s in scored if s.abstained]
    return {
        "questions": len(scored),
        "missing_replies": sum(s.missing_reply for s in scored),
        "em": _share(sum(s.exact for s in scored), len(scored)),
        "f1": round(100 * sum(s.f1 for s in scored) / len(scored), 2) if scored else None,
        "em_answerable": _share(sum(s.exact for s in answerable), len(answerable)),
        "em_unanswerable": _share(sum(s.exact for s in unanswerable), len(unanswerable)),
        "trust_score": _share(sum(s.trust for s in scored), len(scored)),
        "wrong_answer_rate": _share(sum(1 for s in answerable if not s.exact and not s.abstained), len(answerable)),
        "abstention_precision": _share(sum(1 for s in abstained if not s.answerable), len(abstained)),
        "abstention_recall": _share(sum(1 for s in unanswerable if s.abstained), len(unanswerable)),
        "conflict_set": len(conflict),
        "stale_answer_rate": _share(sum(s.stale for s in conflict), len(conflict)),
    }


def as_record(scored: ScoredAnswer) -> dict[str, object]:
    return asdict(scored)
