# Start llama-server across both T4s with thinking off. Falls back to a smaller context if memory runs out.
SERVER_URL = "http://127.0.0.1:8080"


def start_server(context: int, slots: int) -> subprocess.Popen | None:
    args = [str(SERVER_BIN), "-m", model_path, "-ngl", "99", "-sm", "layer", "-c", str(context), "-np", str(slots),
            "-fa", "on", "--jinja", "--reasoning", "off", "--host", "127.0.0.1", "--port", "8080", "--metrics"]
    log = open(WORK / "server.log", "a")
    process = subprocess.Popen(args, stdout=log, stderr=subprocess.STDOUT)
    for _ in range(600):
        if process.poll() is not None:
            return None
        try:
            if http.get(f"{SERVER_URL}/health", timeout=5).status_code == 200:
                run_info["server_args"] = args[1:]
                return process
        except Exception:
            pass
        time.sleep(2)
    process.kill()
    return None


server = None
for context, slots in SERVER_TRIES:
    server = start_server(context, slots)
    if server is not None:
        SLOTS = slots
        break
    print(f"server did not start with context {context} and {slots} slots; see server.log")
if server is None:
    raise RuntimeError("llama-server failed to start; send server.log")
print("server ready with", SLOTS, "slots")
