# Download the Gemma 4 26B-A4B instruct weights, Q4_0 GGUF (Apache-2.0), from Hugging Face.
import re

from huggingface_hub import HfApi, hf_hub_download

api = HfApi()
repo_files = api.list_repo_files(GGUF_REPO)
candidates = [f for f in repo_files if f.endswith(f"{GGUF_QUANT}.gguf")
              and not re.search(r"mmproj|mtp|dflash|draft", f, re.IGNORECASE)]
if len(candidates) != 1:
    raise RuntimeError(f"expected one {GGUF_QUANT} main model file, found {candidates} among {repo_files}")
MODEL_FILE = candidates[0]
repo_info = api.model_info(GGUF_REPO, files_metadata=True)
sibling = next(s for s in repo_info.siblings if s.rfilename == MODEL_FILE)
model_path = hf_hub_download(GGUF_REPO, MODEL_FILE, revision=repo_info.sha, local_dir=str(BUILD / "model"))
run_info["model"] = {"repo": GGUF_REPO, "revision": repo_info.sha, "file": MODEL_FILE, "bytes": sibling.size,
                     "sha256": getattr(sibling.lfs, "sha256", None) if sibling.lfs else None}
print(run_info["model"])
