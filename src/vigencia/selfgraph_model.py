"""Lets SelfGraph's own extraction, entity matching and conflict checks call the same Gemini model the site uses.

SelfGraph accepts any object with an async generate(system=, user=, output=) method as its model. This one sends
the request through the site's rate-limited model call, asks for JSON that fits the output schema, and returns the
parsed object. It raises on a refused, late or unparseable reply, which SelfGraph records as a warning on the insert.
"""

import asyncio
import json
import re
from collections.abc import Callable
from typing import Final, TypeVar

from pydantic import BaseModel

from vigencia.llm.requests import Decoding, LlmReply, LlmRequest

SELFGRAPH_MAX_OUTPUT_TOKENS: Final = 4096
SELFGRAPH_CALL_SECONDS: Final = 150.0
_FENCE: Final = re.compile(r"^```(?:json)?\s*|\s*```$")

T = TypeVar("T", bound=BaseModel)


class ModelRefused(Exception):
    """The model was busy or refused the request."""


def reply_json(text: str) -> str:
    """The JSON object in a reply, without a Markdown fence or text around it."""
    stripped = _FENCE.sub("", text.strip())
    start, end = stripped.find("{"), stripped.rfind("}")
    if start == -1 or end < start:
        return stripped
    return stripped[start : end + 1]


def selfgraph_prompt(system: str, user: str, schema: dict[str, object]) -> str:
    return (
        f"{system}\n\n{user}\n\n"
        "Reply with one JSON object and nothing else. It must match this JSON schema:\n"
        f"{json.dumps(schema, separators=(',', ':'))}"
    )


class SelfGraphModel:
    """SelfGraph's model, backed by the site's model call."""

    concurrency = 1

    def __init__(
        self, complete: Callable[[LlmRequest], LlmReply], tidy: Callable[[object], object] | None = None
    ) -> None:
        """tidy, if given, rewrites each validated extraction (as JSON data) before SelfGraph stores it."""
        self._complete = complete
        self._tidy = tidy
        self.calls = 0
        self.models: set[str] = set()

    async def generate(self, *, system: str, user: str, output: type[T]) -> T:
        request = LlmRequest(
            kind="extract",
            label=f"selfgraph|{output.__name__}",
            prompt=selfgraph_prompt(system, user, output.model_json_schema()),
            decoding=Decoding(max_output_tokens=SELFGRAPH_MAX_OUTPUT_TOKENS),
        )
        self.calls += 1
        try:
            reply = await asyncio.wait_for(asyncio.to_thread(self._complete, request), SELFGRAPH_CALL_SECONDS)
        except TimeoutError as late:
            raise ModelRefused("the live model took too long") from late
        if not reply.ok:
            raise ModelRefused("the live model is busy")
        self.models.add(reply.model_id.split("@")[0])
        result = output.model_validate_json(reply_json(reply.text))
        if self._tidy is None:
            return result
        return output.model_validate(self._tidy(result.model_dump(mode="json")))
