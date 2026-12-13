import json
from collections.abc import Iterable
from pathlib import Path
from typing import cast

from vigencia.llm.requests import LlmReply

CACHE_FIELDS = ("request_id", "model_id", "text", "ok", "error", "input_tokens", "output_tokens", "latency_ms")


def _model_dir_name(model_id: str) -> str:
    return "".join(ch if ch.isalnum() or ch in "-._" else "_" for ch in model_id)


def _reply_from_record(record: dict[str, object]) -> LlmReply:
    return LlmReply(
        request_id=str(record["request_id"]),
        model_id=str(record["model_id"]),
        text=str(record["text"]),
        ok=bool(record["ok"]),
        error=str(record["error"]),
        input_tokens=int(cast(int, record["input_tokens"])),
        output_tokens=int(cast(int, record["output_tokens"])),
        latency_ms=int(cast(int, record["latency_ms"])),
        cached=True,
    )


class ReplyCache:
    def __init__(self, root: Path, model_id: str) -> None:
        self.model_id = model_id
        self.directory = root / _model_dir_name(model_id)
        self.directory.mkdir(parents=True, exist_ok=True)
        self._replies: dict[str, LlmReply] = {}
        for shard in sorted(self.directory.glob("*.jsonl")):
            for line in shard.read_text(encoding="utf-8").splitlines():
                if line.strip():
                    reply = _reply_from_record(json.loads(line))
                    if reply.ok or reply.request_id not in self._replies:
                        self._replies[reply.request_id] = reply

    def get(self, request_id: str) -> LlmReply | None:
        return self._replies.get(request_id)

    def successful(self, request_id: str) -> LlmReply | None:
        reply = self._replies.get(request_id)
        return reply if reply is not None and reply.ok else None

    def add(self, replies: Iterable[LlmReply], shard: str) -> int:
        added = 0
        with (self.directory / f"{shard}.jsonl").open("a", encoding="utf-8") as handle:
            for reply in replies:
                if reply.model_id != self.model_id:
                    raise ValueError(f"reply for {reply.model_id} offered to the cache of {self.model_id}")
                known = self._replies.get(reply.request_id)
                if known is not None and known.ok:
                    continue
                record = {field: getattr(reply, field) for field in CACHE_FIELDS}
                handle.write(json.dumps(record, ensure_ascii=False) + "\n")
                self._replies[reply.request_id] = reply
                added += 1
        return added
