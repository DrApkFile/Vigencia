# Settings. Change nothing here unless the run instructions say so.
import glob
import json
import os
import subprocess
import time
from pathlib import Path

import requests as http

LLAMA_CPP_TAG = "b13209"
LLAMA_CPP_COMMIT = "a48159cd9903ccaaa585f393ec086a0a921d89b5"
GGUF_REPO = "ggml-org/gemma-4-26B-A4B-it-GGUF"
GGUF_QUANT = "Q4_0"
MODEL_ID = "gemma-4-26B-A4B-it-Q4_0@llama.cpp-kaggle-2xT4"
EMBED_MODEL = "BAAI/bge-base-en-v1.5"
EMBED_QUERY_PREFIX = "Represent this sentence for searching relevant passages: "
SERVER_TRIES = [(65536, 4), (32768, 2)]  # (total context, parallel slots): each slot gets 16K tokens
REQUEST_TIMEOUT_S = 1200

WORK = Path("/kaggle/working")
BUILD = Path("/tmp/vigencia")  # outside /kaggle/working so the 15 GB model is not saved as output
BUILD.mkdir(parents=True, exist_ok=True)
ANSWERS = WORK / "answers.jsonl"
RUN_INFO = WORK / "run_info.json"
run_info: dict = {"model_id": MODEL_ID, "llama_cpp_tag": LLAMA_CPP_TAG, "llama_cpp_commit": LLAMA_CPP_COMMIT,
                  "started_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}


def find_input(name: str) -> Path:
    found = sorted(glob.glob(f"/kaggle/input/**/{name}", recursive=True))
    if not found:
        raise FileNotFoundError(f"{name} not found under /kaggle/input: add the batch dataset as an input")
    return Path(found[0])


def optional_input(name: str) -> Path | None:
    found = sorted(glob.glob(f"/kaggle/input/**/{name}", recursive=True))
    return Path(found[0]) if found else None


REQUESTS_FILE = find_input("requests.jsonl")
EMBED_FILE = optional_input("embed_texts.jsonl")  # only the first batch carries texts to embed
MANIFEST = json.loads(find_input("manifest.json").read_text())
if MANIFEST["model_id"] != MODEL_ID:
    raise ValueError(f"batch was built for {MANIFEST['model_id']}, this notebook serves {MODEL_ID}")
run_info["batch"] = MANIFEST["batch"]
print("batch", MANIFEST["batch"], "with", MANIFEST["requests"], "requests and", MANIFEST["embed_texts"], "texts to embed")
print(subprocess.run(["df", "-h", "/tmp", "/kaggle/working"], capture_output=True, text=True).stdout)
print(subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader"],
                     capture_output=True, text=True).stdout)

# Fail fast: the GPU driver must support the CUDA toolkit that llama.cpp is compiled with.
import re as _re

smi = subprocess.run(["nvidia-smi"], capture_output=True, text=True).stdout
nvcc = subprocess.run(["/usr/local/cuda/bin/nvcc", "--version"], capture_output=True, text=True).stdout
driver_cuda = _re.search(r"CUDA Version:\s*(\d+)\.(\d+)", smi)
toolkit_cuda = _re.search(r"release (\d+)\.(\d+)", nvcc)
if not driver_cuda or not toolkit_cuda:
    raise RuntimeError(f"could not read CUDA versions: nvidia-smi says {smi[:300]!r}, nvcc says {nvcc[:300]!r}")
driver_version, toolkit_version = (int(driver_cuda[1]), int(driver_cuda[2])), (int(toolkit_cuda[1]), int(toolkit_cuda[2]))
run_info["cuda"] = {"driver_supports": "%d.%d" % driver_version, "toolkit": "%d.%d" % toolkit_version}
print("CUDA: driver supports", run_info["cuda"]["driver_supports"], "- toolkit", run_info["cuda"]["toolkit"])
if driver_version[0] < toolkit_version[0]:
    raise RuntimeError("the GPU driver is older than the CUDA toolkit; llama.cpp built here would not run")
