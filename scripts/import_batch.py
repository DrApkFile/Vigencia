"""Check a Kaggle outputs zip against the batch it answers, then add its replies to the reply cache."""

import argparse
import json
import shutil
import zipfile
from pathlib import Path

from vigencia.config import CACHE_DIR, WORK_DIR
from vigencia.llm.batch import import_replies
from vigencia.llm.cache import ReplyCache

BATCHES = WORK_DIR / "batches"
RUNS = WORK_DIR / "kaggle"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("outputs_zip", type=Path)
    parser.add_argument("--batch", required=True)
    args = parser.parse_args()
    batch_dir = BATCHES / args.batch
    manifest = json.loads((batch_dir / "manifest.json").read_text(encoding="utf-8"))
    expected = {
        json.loads(line)["request_id"]
        for line in (batch_dir / "requests.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    }
    run_dir = RUNS / args.batch
    run_dir.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(args.outputs_zip) as archive:
        for name in archive.namelist():
            if "/" in name or name.startswith("."):
                raise ValueError(f"unexpected path in outputs zip: {name}")
        archive.extractall(run_dir)
    replies, problems = import_replies(run_dir / "answers.jsonl", manifest["model_id"], expected)
    latest = {reply.request_id: reply for reply in replies if reply.ok}
    cache = ReplyCache(CACHE_DIR, manifest["model_id"])
    added = cache.add(latest.values(), f"kaggle-{args.batch}")
    missing = len(expected - latest.keys())
    run_info = json.loads((run_dir / "run_info.json").read_text(encoding="utf-8"))
    shutil.copy(run_dir / "run_info.json", CACHE_DIR / f"run_info_{args.batch}.json")
    print(f"{len(latest)} of {len(expected)} requests answered, {missing} missing, {added} added to the cache")
    print(f"{len(problems)} problems" + (f"; first: {problems[0]}" if problems else ""))
    keys = ("requests_seconds", "prompt_tokens_per_second_wall", "output_tokens_per_second_wall", "hit_token_cap")
    print({key: run_info.get(key) for key in keys})


if __name__ == "__main__":
    main()
