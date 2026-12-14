import json

import httpx

from vigencia.llm.gemini import FreeTierLimits
from vigencia.llm.groq import GroqBackend
from vigencia.prompts import parse_request

QUICK = FreeTierLimits(requests_per_minute=100, input_tokens_per_minute=1_000_000, concurrency=1, attempts=2)


def test_the_groq_backup_sends_the_same_prompt_and_labels_its_reply() -> None:
    seen: list[dict[str, object]] = []

    def answer(request: httpx.Request) -> httpx.Response:
        seen.append(json.loads(request.content))
        assert request.headers["Authorization"] == "Bearer test-key"
        body = {
            "choices": [{"message": {"role": "assistant", "content": ' {"ok": true} '}}],
            "usage": {"prompt_tokens": 120, "completion_tokens": 7},
        }
        return httpx.Response(200, json=body)

    backend = GroqBackend("test-key", limits=QUICK, transport=httpx.MockTransport(answer))
    request = parse_request("site-parse|Who chaired Acme in 2001?", "Who chaired Acme in 2001?")
    reply = backend.complete(request)
    assert reply.ok and reply.text == '{"ok": true}'
    assert (reply.input_tokens, reply.output_tokens) == (120, 7)
    assert reply.model_id.split("@")[0] == "llama-3.3-70b-versatile on Groq"
    messages = seen[0]["messages"]
    assert isinstance(messages, list) and messages[0] == {"role": "user", "content": request.prompt}


def test_a_refused_groq_call_comes_back_failed_not_empty_success() -> None:
    backend = GroqBackend("k", limits=QUICK, transport=httpx.MockTransport(lambda _: httpx.Response(401)))
    reply = backend.complete(parse_request("site-parse|x", "x"))
    assert not reply.ok and reply.error == "http 401" and reply.text == ""


def test_a_model_the_account_cannot_use_moves_on_to_the_next_groq_model() -> None:
    asked: list[str] = []

    def answer(request: httpx.Request) -> httpx.Response:
        model = str(json.loads(request.content)["model"])
        asked.append(model)
        if model == "llama-3.3-70b-versatile":
            return httpx.Response(404, json={"error": {"message": "no access", "code": "model_not_found"}})
        return httpx.Response(200, json={"choices": [{"message": {"content": "fine"}}], "usage": {}})

    backend = GroqBackend("k", limits=QUICK, transport=httpx.MockTransport(answer))
    reply = backend.complete(parse_request("site-parse|x", "x"))
    assert reply.ok and reply.text == "fine"
    assert asked == ["llama-3.3-70b-versatile", "openai/gpt-oss-120b"]
    assert reply.model_id.startswith("openai/gpt-oss-120b on Groq")
    assert backend.complete(parse_request("site-parse|y", "y")).ok and asked[-1] == "openai/gpt-oss-120b"
