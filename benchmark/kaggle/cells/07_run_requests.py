# Run every request once, writing each reply as it lands so a stopped run can resume where it left off.
from concurrent.futures import ThreadPoolExecutor, as_completed
from threading import Lock

KIND_ORDER = {"parse": 0, "answer": 1, "extract": 2}
batch = [json.loads(line) for line in REQUESTS_FILE.read_text().splitlines() if line.strip()]
batch_ids = {r["request_id"] for r in batch}
# A run that hit Kaggle's session limit resumes from its own output, added to the next version as an input.
resumed = 0
for earlier in sorted(glob.glob("/kaggle/input/**/answers.jsonl", recursive=True)):
    with ANSWERS.open("a") as out:
        for line in Path(earlier).read_text().splitlines():
            record = json.loads(line) if line.strip() else {}
            if record.get("ok") and record.get("model_id") == MODEL_ID and record.get("request_id") in batch_ids:
                out.write(json.dumps(record) + "\n")
                resumed += 1
run_info["resumed_from_earlier_output"] = resumed
done_ids = set()
if ANSWERS.exists():
    for line in ANSWERS.read_text().splitlines():
        record = json.loads(line)
        if record.get("ok"):
            done_ids.add(record["request_id"])
todo = sorted((r for r in batch if r["request_id"] not in done_ids),
              key=lambda r: (KIND_ORDER.get(r["kind"], 9), r["label"].split("|", 1)[-1], r["label"]))
print(len(batch), "requests,", len(done_ids), "already answered,", len(todo), "to run")
write_lock = Lock()


def run_one(request: dict) -> dict:
    started = time.monotonic()
    body = {"messages": request["messages"], "temperature": request["temperature"], "max_tokens": request["max_tokens"],
            "cache_prompt": True, "chat_template_kwargs": {"enable_thinking": False}}
    record = {"request_id": request["request_id"], "model_id": MODEL_ID, "label": request["label"], "text": "",
              "ok": False, "error": "", "input_tokens": 0, "output_tokens": 0, "latency_ms": 0}
    try:
        reply = http.post(f"{SERVER_URL}/v1/chat/completions", json=body, timeout=REQUEST_TIMEOUT_S)
        payload = reply.json()
        if reply.ok:
            choice = payload["choices"][0]
            message = choice.get("message") or {}
            usage = payload.get("usage") or {}
            record.update(text=message.get("content") or "", ok=True, finish_reason=choice.get("finish_reason"),
                          reasoning_chars=len(message.get("reasoning_content") or ""),
                          input_tokens=usage.get("prompt_tokens", 0), output_tokens=usage.get("completion_tokens", 0),
                          timings=payload.get("timings"))
        else:
            record["error"] = f"http {reply.status_code}: {json.dumps(payload)[:300]}"
    except Exception as error:
        record["error"] = f"{type(error).__name__}: {error}"[:300]
    record["latency_ms"] = int((time.monotonic() - started) * 1000)
    return record


def run_all(items: list[dict]) -> tuple[int, int]:
    ok = failed = 0
    with ThreadPoolExecutor(max_workers=SLOTS) as pool, ANSWERS.open("a") as out:
        futures = [pool.submit(run_one, item) for item in items]
        for number, future in enumerate(as_completed(futures), start=1):
            record = future.result()
            with write_lock:
                out.write(json.dumps(record, ensure_ascii=False) + "\n")
                out.flush()
            ok += record["ok"]
            failed += not record["ok"]
            if number % 50 == 0 or number == len(items):
                minutes = (time.monotonic() - run_started) / 60
                print(f"{number}/{len(items)} done, {failed} failed, {minutes:.1f} min")
    return ok, failed


run_started = time.monotonic()
ok, failed = run_all(todo)
if failed:
    answered = {json.loads(line)["request_id"] for line in ANSWERS.read_text().splitlines()
                if json.loads(line).get("ok")}
    retry = [r for r in todo if r["request_id"] not in answered]
    print("retrying", len(retry), "failed requests once")
    run_all(retry)
run_info["requests_seconds"] = round(time.monotonic() - run_started, 1)
