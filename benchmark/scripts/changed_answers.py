"""Exact match on the questions whose answer changed over time, from the per-question evidence of a run.

The "conflict set" is fixed by the scorer before any run: an answerable question whose subject held another
value for the same relation at another time. This reads every arm's evidence file for one split, scores the
arms on that set, and compares each with Vigencia (G1) on the same questions with an exact McNemar test.
Writes benchmark/evidence/<batch>/<set>/changed_answers.json.
"""

import argparse
import json
from math import comb
from pathlib import Path

from vigencia.config import EVIDENCE_DIR


def mcnemar_exact(only_ours: int, only_theirs: int) -> float:
    """Two-sided exact McNemar p-value from the two discordant counts."""
    n = only_ours + only_theirs
    if n == 0:
        return 1.0
    tail = sum(comb(n, i) for i in range(min(only_ours, only_theirs) + 1)) / 2**n
    return min(1.0, 2 * tail)


def read_arm(path: Path, split: str) -> dict[str, dict[str, object]]:
    records = (json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip())
    return {str(record["question_id"]): record for record in records if record["split"] == split}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--batch", default="test1")
    parser.add_argument("--set", dest="set_name", default="test")
    parser.add_argument("--split", default="test.hard")
    args = parser.parse_args()
    run_dir = EVIDENCE_DIR / args.batch / args.set_name
    arms = {path.stem: read_arm(path, args.split) for path in sorted(run_dir.glob("*.jsonl"))}
    ours = arms["G1"]
    changed = sorted(qid for qid, record in ours.items() if record["in_conflict_set"])
    scores: dict[str, dict[str, float]] = {}
    for arm, records in arms.items():
        if not all(qid in records for qid in changed):
            continue
        if all(records[qid]["missing_reply"] for qid in changed):
            continue  # a system that was not run on this set
        right = sum(1 for qid in changed if records[qid]["exact"])
        only_ours = sum(1 for qid in changed if ours[qid]["exact"] and not records[qid]["exact"])
        only_theirs = sum(1 for qid in changed if records[qid]["exact"] and not ours[qid]["exact"])
        scores[arm] = {
            "em": round(100 * right / len(changed), 1),
            "vigencia_right_only": only_ours,
            "vigencia_wrong_only": only_theirs,
            "mcnemar_p": round(mcnemar_exact(only_ours, only_theirs), 4),
        }
    result = {"batch": args.batch, "set": args.set_name, "split": args.split, "questions": len(changed), "arms": scores}
    out = run_dir / "changed_answers.json"
    out.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(out, {arm: v["em"] for arm, v in scores.items()})


if __name__ == "__main__":
    main()
