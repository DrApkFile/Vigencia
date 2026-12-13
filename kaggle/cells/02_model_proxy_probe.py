# Probe Kaggle's "AI Models" allowance (the Model Proxy used by kaggle-benchmarks).
# It records which models the proxy offers here and times ONE tiny call, so we can decide whether a later
# batch should run there. Nothing from this cell is used as an eval answer. The key is never printed.
import requests as http

probe: dict = {"proxy_url_set": "MODEL_PROXY_URL" in os.environ, "proxy_key_set": "MODEL_PROXY_API_KEY" in os.environ,
               "models": [m for m in os.environ.get("LLMS_AVAILABLE", "").split(",") if m]}
if probe["proxy_url_set"] and probe["proxy_key_set"]:
    base = os.environ["MODEL_PROXY_URL"]
    for suffix in ("/openapi", "/genai"):
        base = base.removesuffix(suffix)
    gemma = [m for m in probe["models"] if "gemma-4" in m.lower() and "26b" in m.lower()]
    probe["gemma_4_26b"] = gemma
    if gemma:
        started = time.monotonic()
        try:
            reply = http.post(f"{base}/openapi/chat/completions", timeout=120,
                              headers={"Authorization": f"Bearer {os.environ['MODEL_PROXY_API_KEY']}"},
                              json={"model": gemma[0], "max_tokens": 8, "temperature": 0,
                                    "messages": [{"role": "user", "content": "Reply with the word ready."}]})
            probe["call_status"] = reply.status_code
            body = reply.json() if reply.headers.get("content-type", "").startswith("application/json") else {}
            probe["call_usage"] = body.get("usage")
            probe["call_text"] = ((body.get("choices") or [{}])[0].get("message") or {}).get("content")
            probe["call_error"] = None if reply.ok else reply.text[:500]
        except Exception as error:  # the probe must never stop the batch
            probe["call_error"] = f"{type(error).__name__}: {error}"[:500]
        probe["call_seconds"] = round(time.monotonic() - started, 2)
(WORK / "model_proxy_probe.json").write_text(json.dumps(probe, indent=2))
print(json.dumps(probe, indent=2))
