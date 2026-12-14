"""Exact match by kind of question, for every system, from the per-question evidence of the scored runs.

Kinds come from fields the scorer fixed before any run: whether the answer changed over time (the conflict set),
whether an answer exists at all, and the Wikidata relation in the question id (team, position, employer...).
Reads benchmark/evidence/test1/<set>/ and, when present, the labelled second run in benchmark/evidence/test2/<set>/.
Writes benchmark/evidence/test1/<set>/by_type.json, for test.hard and the human rewordings.
"""

import argparse
import json
from collections.abc import Callable
from pathlib import Path

from vigencia.config import EVIDENCE_DIR

ARMS = {
    "A1k10": "test1",
    "A2k10": "test1",
    "A3k10": "test1",
    "A4": "test1",
    "G1": "test1",
    "G1plus": "test2",
}
RELATIONS = {
    "P54": "sports team",
    "P39": "position held",
    "P108": "employer",
    "P69": "school",
    "P26": "spouse",
}

Record = dict[str, object]


def read_arm(path: Path, split: str) -> dict[str, Record]:
    records = (json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip())
    return {str(record["question_id"]): record for record in records if record["split"] == split}


def relation_of(question_id: str) -> str:
    return question_id.split("#")[1]


def kinds() -> dict[str, Callable[[Record], bool]]:
    rows: dict[str, Callable[[Record], bool]] = {
        "all": lambda r: True,
        "answer changed over time": lambda r: bool(r["in_conflict_set"]),
        "answer never changed": lambda r: bool(r["answerable"]) and not r["in_conflict_set"],
        "no answer exists": lambda r: not r["answerable"],
    }
    for code, name in RELATIONS.items():
        rows[f"relation: {name}"] = lambda r, code=code: relation_of(str(r["question_id"])) == code
    rows["relation: every other kind"] = lambda r: relation_of(str(r["question_id"])) not in RELATIONS
    return rows


def share_right(by_id: dict[str, Record], ids: list[str]) -> float:
    return round(100 * sum(bool(by_id[q]["exact"]) for q in ids) / len(ids), 1)


def table_for(set_name: str, split: str) -> dict[str, object]:
    arms = {
        arm: read_arm(path, split)
        for arm, batch in ARMS.items()
        if (path := EVIDENCE_DIR / batch / set_name / f"{arm}.jsonl").exists()
    }
    questions = arms["G1"]
    table: dict[str, object] = {}
    for kind, keep in kinds().items():
        ids = [qid for qid, record in questions.items() if keep(record)]
        if not ids:
            continue
        scores = {arm: share_right(by_id, ids) for arm, by_id in arms.items()}
        table[kind] = {"questions": len(ids), **scores}
    return table


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--set", dest="set_name", default="test")
    args = parser.parse_args()
    splits = {split: table_for(args.set_name, split) for split in ("test.hard", "human_test.hard")}
    out = EVIDENCE_DIR / "test1" / args.set_name / "by_type.json"
    out.write_text(json.dumps({"runs": ARMS, "splits": splits}, indent=2) + "\n", encoding="utf-8")
    for split, table in splits.items():
        for kind, row in table.items():
            print(split, kind, row)


if __name__ == "__main__":
    main()
