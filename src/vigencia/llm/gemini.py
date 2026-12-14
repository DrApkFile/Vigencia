import random
import threading
import time
from collections import deque
from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Final, cast

import httpx

from vigencia.llm.requests import LlmReply, LlmRequest

GEMINI_ENDPOINT: Final = "https://generativelanguage.googleapis.com/v1beta/models"
DEFAULT_KEY_FILE: Final = Path("/mnt/project-files/.secrets/gemini.key")
RETRYABLE_STATUS: Final = frozenset({429, 500, 503, 504})
MAX_ATTEMPTS: Final = 6
CHARS_PER_TOKEN_ESTIMATE: Final = 3.5


@dataclass(frozen=True)
class FreeTierLimits:
    requests_per_minute: int = 28
    input_tokens_per_minute: int = 15_000
    concurrency: int = 4
    timeout_seconds: float = 120.0
    attempts: int = MAX_ATTEMPTS


class MinuteBudget:
    def __init__(self, limits: FreeTierLimits) -> None:
        self._limits = limits
        self._events: deque[tuple[float, int]] = deque()
        self._lock = threading.Lock()

    def acquire(self, tokens: int) -> None:
        tokens = min(tokens, self._limits.input_tokens_per_minute)
        while True:
            with self._lock:
                now = time.monotonic()
                while self._events and now - self._events[0][0] >= 60:
                    self._events.popleft()
                used_tokens = sum(spent for _, spent in self._events)
                if (
                    len(self._events) < self._limits.requests_per_minute
                    and used_tokens + tokens <= self._limits.input_tokens_per_minute
                ):
                    self._events.append((now, tokens))
                    return
                wait = 60 - (now - self._events[0][0]) + 0.05
            time.sleep(max(0.2, wait))


def read_key(key_file: Path = DEFAULT_KEY_FILE) -> str:
    key = key_file.read_text(encoding="utf-8").strip()
    if not key:
        raise ValueError(f"key file {key_file} is empty")
    return key


def _reply_text(payload: dict[str, object]) -> str:
    candidates = cast(list[dict[str, object]], payload.get("candidates") or [])
    if not candidates:
        return ""
    content = cast(dict[str, object], candidates[0].get("content") or {})
    parts = cast(list[dict[str, object]], content.get("parts") or [])
    return "".join(str(part.get("text", "")) for part in parts if not part.get("thought"))


class GeminiBackend:
    def __init__(self, model: str, key: str, limits: FreeTierLimits | None = None) -> None:
        self.model = model
        self.model_id = f"{model}@gemini-api"
        self._limits = limits or FreeTierLimits()
        self._budget = MinuteBudget(self._limits)
        self._client = httpx.Client(
            timeout=self._limits.timeout_seconds,
            headers={"x-goog-api-key": key},
            limits=httpx.Limits(max_connections=self._limits.concurrency * 2),
        )

    def _body(self, request: LlmRequest) -> dict[str, object]:
        return {
            "contents": [{"role": "user", "parts": [{"text": request.prompt}]}],
            "generationConfig": {
                "temperature": request.decoding.temperature,
                "maxOutputTokens": request.decoding.max_output_tokens,
                "thinkingConfig": {"thinkingBudget": 0}
                if self.model.startswith("gemini-2.5")
                else {"thinkingLevel": "minimal"},
            },
        }

    def complete(self, request: LlmRequest) -> LlmReply:
        request_id = request.request_id(self.model_id)
        estimate = int(len(request.prompt) / CHARS_PER_TOKEN_ESTIMATE) + 50
        last_error = ""
        started = time.monotonic()
        for attempt in range(self._limits.attempts):
            self._budget.acquire(estimate)
            try:
                response = self._client.post(
                    f"{GEMINI_ENDPOINT}/{self.model}:generateContent", json=self._body(request)
                )
            except httpx.HTTPError as error:
                last_error = f"transport: {type(error).__name__}"
            else:
                if response.status_code == 200:
                    payload = cast(dict[str, object], response.json())
                    usage = cast(dict[str, int], payload.get("usageMetadata") or {})
                    return LlmReply(
                        request_id=request_id,
                        model_id=self.model_id,
                        text=_reply_text(payload).strip(),
                        ok=True,
                        error="",
                        input_tokens=int(usage.get("promptTokenCount", 0)),
                        output_tokens=int(usage.get("candidatesTokenCount", 0))
                        + int(usage.get("thoughtsTokenCount", 0)),
                        latency_ms=int((time.monotonic() - started) * 1000),
                        cached=False,
                    )
                last_error = f"http {response.status_code}"
                if response.status_code not in RETRYABLE_STATUS:
                    break
            time.sleep(min(60.0, (2**attempt) * 2 + random.uniform(0, 2)))
        return LlmReply(
            request_id, self.model_id, "", False, last_error, 0, 0, int((time.monotonic() - started) * 1000), False
        )

    def complete_many(self, requests: Sequence[LlmRequest]) -> list[LlmReply]:
        with ThreadPoolExecutor(self._limits.concurrency) as pool:
            return list(pool.map(self.complete, requests))
