import hashlib
import json
from dataclasses import dataclass
from typing import Final, Literal

RequestKind = Literal["answer", "parse", "extract"]
PROMPT_SCHEMA_VERSION: Final = 1


@dataclass(frozen=True)
class Decoding:
    max_output_tokens: int
    temperature: float = 0.0


@dataclass(frozen=True)
class LlmRequest:
    kind: RequestKind
    label: str
    prompt: str
    decoding: Decoding

    def request_id(self, model_id: str) -> str:
        material = json.dumps(
            {
                "v": PROMPT_SCHEMA_VERSION,
                "model": model_id,
                "prompt": self.prompt,
                "temperature": self.decoding.temperature,
                "max_output_tokens": self.decoding.max_output_tokens,
            },
            sort_keys=True,
            ensure_ascii=False,
        )
        return hashlib.sha256(material.encode("utf-8")).hexdigest()


@dataclass(frozen=True)
class LlmReply:
    request_id: str
    model_id: str
    text: str
    ok: bool
    error: str
    input_tokens: int
    output_tokens: int
    latency_ms: int
    cached: bool
