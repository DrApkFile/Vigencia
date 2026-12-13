import json
from collections.abc import Sequence
from pathlib import Path
from typing import Final, cast

from vigencia.llm.requests import LlmReply, LlmRequest

KAGGLE_MODEL_ID: Final = "gemma-4-26B-A4B-it-Q4_0@llama.cpp-kaggle-2xT4"


def export_requests(requests: Sequence[LlmRequest], model_id: str, path: Path) -> int:
    seen: set[str] = set()
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for request in requests:
            request_id = request.request_id(model_id)
            if request_id in seen:
                continue
            seen.add(request_id)
            record = {
                "request_id": request_id,
                "kind": request.kind,
                "label": request.label,
                "messages": [{"role": "user", "content": request.prompt}],
                "temperature": request.decoding.temperature,
                "max_tokens": request.decoding.max_output_tokens,
            }
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")
    return len(seen)


def import_replies(path: Path, model_id: str, expected_ids: set[str]) -> tuple[list[LlmReply], list[str]]:
    replies: list[LlmReply] = []
    problems: list[str] = []
    for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        if not line.strip():
            continue
        record = cast(dict[str, object], json.loads(line))
        request_id = str(record.get("request_id", ""))
        if request_id not in expected_ids:
            problems.append(f"line {number}: request {request_id[:12]} was not in the exported batch")
            continue
        if record.get("model_id") != model_id:
            problems.append(f"line {number}: model {record.get('model_id')} is not {model_id}")
            continue
        replies.append(
            LlmReply(
                request_id=request_id,
                model_id=model_id,
                text=str(record.get("text", "")).strip(),
                ok=bool(record.get("ok")),
                error=str(record.get("error", "")),
                input_tokens=int(cast(int, record.get("input_tokens", 0))),
                output_tokens=int(cast(int, record.get("output_tokens", 0))),
                latency_ms=int(cast(int, record.get("latency_ms", 0))),
                cached=False,
            )
        )
    return replies, problems
