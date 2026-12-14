"""Answer a batch built with --backend gemini-api through the Gemini API, the fallback when Kaggle's GPU queue
leaves no time for the Kaggle run (decision log, 13 Dec 23:15).

Writes answers.jsonl and run_info.json in the same shape the Kaggle notebook returns, then zips them, so
import_batch.py and run_eval.py treat the result exactly like a Kaggle outputs zip. It can be stopped and
started again: requests already answered are kept and skipped. The key is read from a file, never printed.
"""

import argparse
import json
import random
import sys
import threading
import time
import zipfile
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime
from pathlib import Path
from typing import Final, cast

import httpx

from vigencia.config import WORK_DIR
from vigencia.llm.gemini import DEFAULT_KEY_FILE, GEMINI_ENDPOINT, FreeTierLimits, MinuteBudget, read_key

API_SUFFIX: Final = "@gemini-api"
CHARS_PER_TOKEN_ESTIMATE: Final = 3.5
MAX_ATTEMPTS: Final = 8
RETRYABLE: Final = frozenset({429, 500, 503, 504})


class DailyLimitReached(RuntimeError):
    pass


def body(record: dict[str, object]) -> dict[str, object]:
    messages = cast(list[dict[str, str]], record["messages"])
    return {
        "contents": [{"role": "user", "parts": [{"text": messages[0]["content"]}]}],
        "generationConfig": {
            "temperature": record["temperature"],
            "maxOutputTokens": record["max_tokens"],
            # The Kaggle run serves the model with reasoning off; minimal is the closest the API allows.
            "thinkingConfig": {"thinkingLevel": "minimal"},
        },
    }


def answer_text(payload: dict[str, object]) -> tuple[str, str]:
    candidates = cast(list[dict[str, object]], payload.get("candidates") or [])
    if not candidates:
        return "", "no candidates"
    content = cast(dict[str, object], candidates[0].get("content") or {})
    parts = cast(list[dict[str, object]], content.get("parts") or [])
    text = "".join(str(part.get("text", "")) for part in parts if not part.get("thought")).strip()
    return text, "" if text else f"empty reply ({candidates[0].get('finishReason', 'unknown')})"


class Runner:
    def __init__(self, model: str, model_id: str, key: str, limits: FreeTierLimits, out: Path) -> None:
        self.model, self.model_id, self.limits = model, model_id, limits
        self.budget = MinuteBudget(limits)
        self.client = httpx.Client(timeout=limits.timeout_seconds, headers={"x-goog-api-key": key})
        self.out = out
        self.lock = threading.Lock()
        self.stop = threading.Event()
        self.done = self.failed = self.prompt_tokens = self.output_tokens = 0

    def answer(self, record: dict[str, object]) -> None:
        if self.stop.is_set():
            return
        prompt = cast(list[dict[str, str]], record["messages"])[0]["content"]
        estimate = int(len(prompt) / CHARS_PER_TOKEN_ESTIMATE) + 50
        started = time.monotonic()
        result: dict[str, object] = {"ok": False, "error": "", "text": ""}
        for attempt in range(MAX_ATTEMPTS):
            if self.stop.is_set():
                return
            self.budget.acquire(estimate)
            try:
                response = self.client.post(f"{GEMINI_ENDPOINT}/{self.model}:generateContent", json=body(record))
            except httpx.HTTPError as error:
                result["error"] = f"transport: {type(error).__name__}"
            else:
                if response.status_code == 200:
                    payload = cast(dict[str, object], response.json())
                    usage = cast(dict[str, int], payload.get("usageMetadata") or {})
                    text, problem = answer_text(payload)
                    result = {
                        "ok": not problem,
                        "error": problem,
                        "text": text,
                        "input_tokens": int(usage.get("promptTokenCount", 0)),
                        "output_tokens": int(usage.get("candidatesTokenCount", 0)),
                        "reasoning_tokens": int(usage.get("thoughtsTokenCount", 0)),
                    }
                    break
                result["error"] = f"http {response.status_code}"
                print(f"attempt {attempt + 1}: http {response.status_code}", file=sys.stderr, flush=True)
                if response.status_code == 429 and "PerDay" in response.text:
                    self.stop.set()
                    raise DailyLimitReached("the API's requests-per-day limit was reached")
                if response.status_code not in RETRYABLE:
                    break
            time.sleep(min(60.0, (2**attempt) * 2 + random.uniform(0, 2)))
        record_out = {
            "request_id": record["request_id"],
            "model_id": self.model_id,
            "latency_ms": int((time.monotonic() - started) * 1000),
            "input_tokens": 0,
            "output_tokens": 0,
        } | result
        with self.lock:
            with self.out.open("a", encoding="utf-8") as handle:
                handle.write(json.dumps(record_out, ensure_ascii=False) + "\n")
            self.done += 1
            self.failed += 0 if record_out["ok"] else 1
            self.prompt_tokens += int(cast(int, record_out.get("input_tokens", 0)))
            self.output_tokens += int(cast(int, record_out.get("output_tokens", 0)))


def answered(path: Path) -> set[str]:
    if not path.exists():
        return set()
    ids: set[str] = set()
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            record = json.loads(line)
            if record.get("ok"):
                ids.add(str(record["request_id"]))
    return ids


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--batch", required=True, help="a batch built with build_batch.py --backend gemini-api")
    parser.add_argument("--key-file", type=Path, default=DEFAULT_KEY_FILE)
    parser.add_argument("--tokens-per-minute", type=int, default=12_000, help="kept below the 16K limit for the site")
    parser.add_argument("--requests-per-minute", type=int, default=25)
    parser.add_argument("--concurrency", type=int, default=3)
    parser.add_argument("--limit", type=int, default=0, help="answer at most this many requests, for a dry run")
    args = parser.parse_args()
    batch_dir = WORK_DIR / "batches" / args.batch
    manifest = json.loads((batch_dir / "manifest.json").read_text(encoding="utf-8"))
    model_id = str(manifest["model_id"])
    if not model_id.endswith(API_SUFFIX):
        parser.error(f"batch {args.batch} was built for {model_id}, not the Gemini API")
    records = [json.loads(line) for line in (batch_dir / "requests.jsonl").read_text(encoding="utf-8").splitlines()]
    run_dir = WORK_DIR / "api" / args.batch
    run_dir.mkdir(parents=True, exist_ok=True)
    answers = run_dir / "answers.jsonl"
    already = answered(answers)
    todo = [record for record in records if record["request_id"] not in already]
    if args.limit:
        todo = todo[: args.limit]
    limits = FreeTierLimits(args.requests_per_minute, args.tokens_per_minute, args.concurrency, 180.0)
    runner = Runner(model_id.removesuffix(API_SUFFIX), model_id, read_key(args.key_file), limits, answers)
    started_at = datetime.now(UTC).isoformat(timespec="seconds")
    started = time.monotonic()
    print(f"{len(records)} requests, {len(already)} already answered, {len(todo)} to go", flush=True)
    stopped = ""

    def progress() -> None:
        while not runner.stop.is_set() and runner.done < len(todo):
            time.sleep(300)
            minutes = (time.monotonic() - started) / 60
            print(f"{runner.done}/{len(todo)} done, {runner.failed} failed, {minutes:.0f} min", flush=True)

    threading.Thread(target=progress, daemon=True).start()
    with ThreadPoolExecutor(args.concurrency) as pool:
        for future in [pool.submit(runner.answer, record) for record in todo]:
            try:
                future.result()
            except DailyLimitReached as error:
                stopped = str(error)
    runner.stop.set()
    seconds = time.monotonic() - started
    ok = answered(answers)
    run_info = {
        "batch": args.batch,
        "backend": "gemini-api",
        "model": model_id.removesuffix(API_SUFFIX),
        "model_id": model_id,
        "thinking": "minimal",
        "requests": len(records),
        "answered_ok": len(ok & {r["request_id"] for r in records}),
        "started_at": started_at,
        "finished_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "requests_seconds": round(seconds),
        "prompt_tokens_this_session": runner.prompt_tokens,
        "output_tokens_this_session": runner.output_tokens,
        "pacing": {"tokens_per_minute": args.tokens_per_minute, "requests_per_minute": args.requests_per_minute},
        "stopped": stopped,
    }
    (run_dir / "run_info.json").write_text(json.dumps(run_info, indent=2) + "\n", encoding="utf-8")
    with zipfile.ZipFile(run_dir / "outputs.zip", "w", zipfile.ZIP_DEFLATED) as archive:
        archive.write(answers, "answers.jsonl")
        archive.write(run_dir / "run_info.json", "run_info.json")
    print(json.dumps(run_info), flush=True)


if __name__ == "__main__":
    main()
