# Summarise throughput and package everything to download as one zip.
import zipfile

latest: dict[str, dict] = {}
for line in ANSWERS.read_text().splitlines():
    record = json.loads(line)
    if record["ok"] or record["request_id"] not in latest:
        latest[record["request_id"]] = record
records = list(latest.values())
ok_records = [r for r in records if r["ok"]]
prompt_tokens = sum(r["input_tokens"] for r in ok_records)
output_tokens = sum(r["output_tokens"] for r in ok_records)
seconds = max(run_info.get("requests_seconds", 1), 1)
run_info.update(
    requests_total=len({json.loads(line)["request_id"] for line in REQUESTS_FILE.read_text().splitlines() if line}),
    requests_ok=len(ok_records), requests_failed=len(records) - len(ok_records),
    hit_token_cap=sum(1 for r in ok_records if r.get("finish_reason") == "length"),
    reasoning_chars_total=sum(r.get("reasoning_chars", 0) for r in ok_records),
    prompt_tokens=prompt_tokens, output_tokens=output_tokens,
    prompt_tokens_per_second_wall=round(prompt_tokens / seconds, 1),
    output_tokens_per_second_wall=round(output_tokens / seconds, 1),
    gpus=subprocess.run(["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"], capture_output=True,
                        text=True).stdout.split("\n")[:-1],
    finished_utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()))
RUN_INFO.write_text(json.dumps(run_info, indent=2))
bundle = WORK / f"vigencia_{MANIFEST['batch']}_outputs.zip"
with zipfile.ZipFile(bundle, "w", zipfile.ZIP_DEFLATED) as archive:
    for name in ("answers.jsonl", "run_info.json", "model_proxy_probe.json", "embeddings.npy", "embed_ids.txt",
                 "server.log"):
        if (WORK / name).exists():
            archive.write(WORK / name, name)
server.terminate()
print(json.dumps({k: v for k, v in run_info.items() if k != "server_args"}, indent=2))
print("download", bundle.name, "from the Output tab")
