# Reality spikes (build day)

Each row was run on the build machine on the date given. Numbers are what the live system did.
Planned spikes and their decision rules are in the briefing (`REALITY_SPIKES.md` there).

| # | Claim | Spike | Result | Date (UTC) | Decision |
|---|---|---|---|---|---|
| 0 | TimeQA counts | `make data`, loaders | 3,078 test.hard / 989 human_test.hard on 749 pages, 20,557 paragraphs, 465 unanswerable; dev.hard 3,087 on 748 pages, 8 shared with test | 2026-12-13 01:24 | As planned |
| 0c | Read layer over dated facts | Gold timelines from annotated_dev.json as facts, template parse, interval read | 97.1% EM on 3,087 dev.hard (99.2% answerable, 83.8% unanswerable) | 2026-12-13 01:24 | Read policy fixed from dev: overlap ties go to the later start; "after" picks the latest start that contains the time |
| 1b | Dense embeddings | Download a local model | huggingface.co refused by this machine's network | 2026-12-13 01:19 | Superseded 02:00: the vector arm embeds with BAAI/bge-base-en-v1.5 on the Kaggle GPU (one deterministic pass, no rate limit); declared |
| 3 | HydraDB 0.5.0 runs | `docker pull ghcr.io/hydra-db/hydradb:0.5.0` | Refused: pkg-containers.githubusercontent.com blocked here | 2026-12-13 01:20 | Built v0.5.0 (5839074) from source: `graph-node 0.1.0+58390740c6d7`, started by `scripts/hydradb_node.sh` |
| 3b | SelfGraph connects | `HydraDBStore` over Bolt, SelfGraph main 935488f9 | Connected; `insert.facts` wrote 4 entities, 3 relations, no warnings | 2026-12-13 01:42 | As planned |
| 4 | Date compare in `WHERE` on relation properties | `run_cypher` with `r.start <= '2010'` | Properties are not top-level edge fields (`r.start` reads null), so no rows | 2026-12-13 01:43 | Interval logic in our read layer after one read per subject, as the fallback says |
| 5 | Relation properties round-trip | Insert `start`, `end`, `source_paragraph`, `sentence`; `relations.list` | Round-trip exact; a `None` value is dropped, not stored | 2026-12-13 01:42 | Store only present dates; absence means unknown |
| 9 | Model ids on the run date | `GET /v1beta/models` with the key | `gemma-4-26b-a4b-it` and `gemma-4-31b-it` listed (262,144 input tokens); `thinkingBudget` rejected for Gemma; `thinkingLevel: minimal` gives 0 thought tokens (default spent 4,855 thought tokens and 104 s on one call) | 2026-12-13 01:28 | Every Gemma call sends `thinkingLevel: minimal`, temperature 0 |
| 10 | Free-tier limits | 70 calls paced at 28/min for 150 s, ~880 tokens a call | 39 ok, 24 × 429 (`generate_content_free_tier_input_token_count`, limit 16,000 a minute), 7 × 503 (high demand); about 12,400 tokens a minute usable; p50 1.1 s, p95 16 s | 2026-12-13 01:33 | About 0.75M tokens an hour: the full plan would take about 40 hours here. Plan the Kaggle batch route (spike 12) for the main backend |
| 12 | Kaggle 2 × T4 speed | `kaggle/vigencia_batch.ipynb` on batch dev1 (1,910 requests, about 3.2M prompt tokens) | Kaggle is blocked from this machine; runs in Kenephil's notebook | | Pending |
| 13 | Kaggle "AI Models" allowance | Read kaggle-benchmarks 0.6.3 from PyPI | It is Kaggle's Model Proxy: an OpenAI-style endpoint (`MODEL_PROXY_URL` + `/openapi`, key in `MODEL_PROXY_API_KEY`, models listed in `LLMS_AVAILABLE`) that returns a cost per call; the library turns temperature off for proxy models, and Gemma gets no structured output | 2026-12-13 01:55 | The notebook records whether the proxy is present and lists a Gemma 4 26B model, and times one tiny call. Not used for answers until a run shows it accepts temperature 0; one backend serves every compared arm |
| 13b | Kaggle AI Models proxy inside a GPU notebook | dev1 run, version 1 | `MODEL_PROXY_URL` and its key are not set and no models are listed in a normal GPU notebook | 2026-12-13 13:00 | The proxy is out; the probe cell is removed from the notebook |
| 15 | Kaggle image builds llama.cpp b13209 with CUDA | dev1 run, version 1 | Image has CUDA 13.0.88, GCC 13.3, Python 3.13; CMake stopped: target `CUDA::cuda_driver` not found (FindCUDAToolkit found no `libcuda.so`). bge embeddings worked: 47,679 vectors in 75.8 s | 2026-12-13 13:00 | Notebook now passes the driver library to CMake (stub or the driver's own `libcuda.so.1`), falls back to `GGML_CUDA_NO_VMM=ON`, checks the driver supports the toolkit, and builds before the slow steps |
| 14 | Kaggle TPU hours | — | llama.cpp has no TPU backend; a JAX path would cost build hours | 2026-12-13 01:55 | Not used unless the T4 run is too slow |

## HydraDB restart on the same local store (13 Dec)

Seen: after graph-node 0.5.0 was stopped and started again on the same `LOCAL_PATH`, writes that
SelfGraph sends failed with "PutMode::Update not yet implemented by LocalFileSystem". The same build
on an empty store works. We read this as the local object store lacking conditional updates on
reopen; unverified against HydraDB's code. What we do: every start of the site (`app/start.sh`) moves
an old store aside and begins empty, then loads the preloaded timelines again, which takes seconds.
People added on the site therefore last until the next restart, and the add form says so.

