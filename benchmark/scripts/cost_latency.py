"""Tokens and time per test question, by system, from the cached Kaggle replies of a batch.

Needs the batch's requests (benchmark/data/work/batches/<batch>/requests.jsonl, rebuilt by
`build_batch.py --batch <batch>` if missing) to know which reply belongs to which system and question, and
the native1 summary for the SelfGraph read times. Writes benchmark/evidence/<batch>/<set>/cost_latency.json.
"""

import argparse
import json
import statistics
from collections import defaultdict
from pathlib import Path
from typing import Any

from vigencia.config import CACHE_DIR, EVIDENCE_DIR, WORK_DIR


def percentile(values: list[float], share: float) -> float:
    ordered = sorted(values)
    return ordered[min(len(ordered) - 1, int(share * len(ordered)))]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--batch", default="test1")
    parser.add_argument("--set", dest="set_name", default="test")
    args = parser.parse_args()
    batch_dir = WORK_DIR / "batches" / args.batch
    manifest = json.loads((batch_dir / "manifest.json").read_text(encoding="utf-8"))
    questions = {key.split("|", 1)[1] for key in manifest["sets"][args.set_name]["question_keys"]}
    label_of = {
        r["request_id"]: r["label"] for r in map(json.loads, (batch_dir / "requests.jsonl").open(encoding="utf-8"))
    }
    replies: list[dict[str, Any]] = []
    for path in sorted(Path(CACHE_DIR).glob(f"*/kaggle-{args.batch}.jsonl")):
        replies += [r for r in map(json.loads, path.open(encoding="utf-8")) if r.get("ok")]
    by_arm: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for reply in replies:
        label = label_of.get(reply["request_id"])
        if label is None:
            continue
        arm, key = label.split("|", 1)
        if arm.startswith("extract"):
            by_arm["extract_per_page_part"].append(reply)
        elif key in questions:
            by_arm[arm].append(reply)
    total = len(manifest["sets"][args.set_name]["question_keys"])
    table: dict[str, dict[str, object]] = {}
    for arm, rows in sorted(by_arm.items()):
        seconds = [r["latency_ms"] / 1000 for r in rows]
        table[arm] = {
            "replies": len(rows),
            "input_tokens_mean": round(statistics.mean(r["input_tokens"] for r in rows)),
            "output_tokens_mean": round(statistics.mean(r["output_tokens"] for r in rows), 1),
            "seconds_median": round(statistics.median(seconds), 1),
            "seconds_p90": round(percentile(seconds, 0.9), 1),
        }
    parse = by_arm.get("parse", [])
    native = EVIDENCE_DIR / "native1" / args.set_name / "summary.json"
    timing: dict[str, Any] = json.loads(native.read_text(encoding="utf-8"))["timing"] if native.exists() else {}
    result: dict[str, Any] = {
        "batch": args.batch,
        "set": args.set_name,
        "questions": total,
        "by_request_kind": table,
        "vigencia_model_parse_questions": len(parse),
        "vigencia_template_questions": total - len(parse),
        "vigencia_tokens_per_question": {
            "input": round(sum(r["input_tokens"] for r in parse) / total),
            "output": round(sum(r["output_tokens"] for r in parse) / total, 1),
        },
        "selfgraph_read_ms": {"median": timing.get("read_ms_median"), "p90": timing.get("read_ms_p90")},
        "note": "Kaggle 2xT4, four requests at once: times are indicative. Page reading is paid once per page part.",
    }
    out = EVIDENCE_DIR / args.batch / args.set_name / "cost_latency.json"
    out.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result["by_request_kind"]), json.dumps(result["vigencia_tokens_per_question"]))


if __name__ == "__main__":
    main()
