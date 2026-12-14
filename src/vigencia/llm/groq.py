"""A backup model for the live site only, through Groq's OpenAI-style chat API.

The scored runs never use it: they read replies from Kaggle or the Gemini API, and each reply carries the model
that wrote it. The site turns to Groq only when Google turns both Gemini models away, and labels the reply.
"""

import random
import time
from typing import Final, cast

import httpx

from vigencia.llm.gemini import CHARS_PER_TOKEN_ESTIMATE, RETRYABLE_STATUS, FreeTierLimits, MinuteBudget
from vigencia.llm.requests import LlmReply, LlmRequest

GROQ_ENDPOINT: Final = "https://api.groq.com/openai/v1/chat/completions"
GROQ_MODELS: Final = ("llama-3.3-70b-versatile", "openai/gpt-oss-120b", "openai/gpt-oss-20b")


def _error_code(response: httpx.Response) -> str:
    """Groq's short error code, such as model_not_found; never the message text."""
    try:
        error = cast(dict[str, object], cast(dict[str, object], response.json()).get("error") or {})
    except ValueError:
        return ""
    code = str(error.get("code") or error.get("type") or "")
    return code if code.replace("_", "").isalnum() and len(code) <= 40 else ""


def _reply_text(payload: dict[str, object]) -> str:
    choices = cast(list[dict[str, object]], payload.get("choices") or [])
    if not choices:
        return ""
    message = cast(dict[str, object], choices[0].get("message") or {})
    return str(message.get("content") or "")


class GroqBackend:
    def __init__(
        self,
        key: str,
        models: tuple[str, ...] = GROQ_MODELS,
        limits: FreeTierLimits | None = None,
        transport: httpx.BaseTransport | None = None,
    ) -> None:
        self._models = list(models)
        self._limits = limits or FreeTierLimits(
            requests_per_minute=25, input_tokens_per_minute=10_000, concurrency=2, timeout_seconds=40, attempts=2
        )
        self._budget = MinuteBudget(self._limits)
        self._client = httpx.Client(
            timeout=self._limits.timeout_seconds, headers={"Authorization": f"Bearer {key}"}, transport=transport
        )

    @property
    def model(self) -> str:
        return self._models[0]

    @property
    def model_id(self) -> str:
        return f"{self.model} on Groq@groq-api"

    def _body(self, request: LlmRequest) -> dict[str, object]:
        body: dict[str, object] = {
            "model": self.model,
            "messages": [{"role": "user", "content": request.prompt}],
            "temperature": request.decoding.temperature,
            "max_completion_tokens": request.decoding.max_output_tokens,
        }
        if self.model.startswith("openai/gpt-oss"):
            body["reasoning_effort"] = "low"
        return body

    def complete(self, request: LlmRequest) -> LlmReply:
        request_id = request.request_id(self.model_id)
        estimate = int(len(request.prompt) / CHARS_PER_TOKEN_ESTIMATE) + 50
        last_error = ""
        started = time.monotonic()
        attempt = 0
        while attempt < self._limits.attempts:
            self._budget.acquire(estimate)
            try:
                response = self._client.post(GROQ_ENDPOINT, json=self._body(request))
            except httpx.HTTPError as error:
                last_error = f"transport: {type(error).__name__}"
            else:
                if response.status_code == 200:
                    payload = cast(dict[str, object], response.json())
                    usage = cast(dict[str, int], payload.get("usage") or {})
                    return LlmReply(
                        request_id=request_id,
                        model_id=self.model_id,
                        text=_reply_text(payload).strip(),
                        ok=True,
                        error="",
                        input_tokens=int(usage.get("prompt_tokens", 0)),
                        output_tokens=int(usage.get("completion_tokens", 0)),
                        latency_ms=int((time.monotonic() - started) * 1000),
                        cached=False,
                    )
                code = _error_code(response)
                last_error = f"http {response.status_code} {code}".strip()
                if response.status_code == 404 and len(self._models) > 1:
                    self._models.pop(0)  # this account can't use that model: move on to the next for good
                    continue  # a model switch doesn't use up an attempt
                if response.status_code not in RETRYABLE_STATUS:
                    break
            attempt += 1
            if attempt < self._limits.attempts:
                time.sleep(min(10.0, (2**attempt) * 2 + random.uniform(0, 1)))
        return LlmReply(
            request_id, self.model_id, "", False, last_error, 0, 0, int((time.monotonic() - started) * 1000), False
        )
