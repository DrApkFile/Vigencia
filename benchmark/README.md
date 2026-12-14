# The benchmark harness

Everything needed to check or rerun Vigencia's numbers. The fast path replays the recorded model replies, so it
needs no API key and no GPU; the slow path reruns the model on Kaggle.

## Check the numbers (about 5 minutes, no key, no GPU)

You need Python 3.12 or newer, [uv](https://docs.astral.sh/uv/), and HydraDB's `graph-node` 0.5.0 on your
PATH (build it from https://github.com/hydra-db/hydradb at tag v0.5.0, or use the image
`ghcr.io/hydra-db/hydradb:0.5.0`).

```
make data       # downloads TimeQA at its pinned commit and checks it against the pinned hashes
make hydradb    # in a second terminal: HydraDB on 127.0.0.1:7687, on an empty store
make eval       # replays every cached reply, stores the timelines in HydraDB, scores every arm
```

`make eval` writes `benchmark/evidence/<batch>/<set>/`: one JSON line per question for every arm (its answer and
how the official scorer marked it), and `summary.json` with every metric and paired comparison. If your files
match the committed ones, you have reproduced the result. `git diff benchmark/evidence` shows any difference.

Start HydraDB on an empty store each time: 0.5.0's local store refuses writes after a restart on the same
folder (`docs/REALITY_SPIKES.md`).

## What is in this folder

| Path | What it holds |
|---|---|
| `PREREGISTRATION.md` | Arms, metrics, pass lines and the test sample, written before the test answers existed |
| `scripts/fetch_data.py` | Downloads TimeQA hard and checks it against `src/vigencia/data_pins.py` |
| `scripts/build_batch.py` | Writes every request a run needs (extraction, question parsing, every arm's answer) into a batch |
| `kaggle/` | The notebook that runs a batch on Kaggle's free 2x T4 with llama.cpp, and its cells |
| `scripts/import_batch.py` | Adds a finished Kaggle run's replies to the cache |
| `cache/<model>/` | Every model reply, keyed by the exact request, so scoring never calls a model |
| `scripts/run_eval.py` | Builds each page's timeline from the cached extraction, stores it in HydraDB through SelfGraph, answers with every arm and scores them |
| `evidence/<batch>/<set>/` | Per-question records for every arm, and `summary.json` |
| `data/` | TimeQA and run outputs, downloaded or rebuilt, never committed |

The scoring core lives in `src/vigencia` (the same code the site uses) and the official TimeQA scorer is
vendored unchanged in `vendor/timeqa`.

## Rerun the model (hours, a free Kaggle account)

1. `uv run python benchmark/scripts/build_batch.py ...` writes the requests for a batch (see `--help`; the
   exact batches run so far are `dev1` and `test1`; the labelled second run `test2` is built and scored by
   `scripts/g1plus.py`).
2. Upload the batch folder and `kaggle/vigencia_batch.ipynb` to Kaggle, choose GPU T4 x2 with internet on,
   and run it. It builds llama.cpp, downloads the model, and answers every request at temperature 0.
3. `make import ZIP=<outputs zip> BATCH=<name>` adds the replies to the cache, then `make eval`.

Replies from a rerun will differ slightly from ours, because a quantised model on a GPU is not bit-for-bit
deterministic. That is why the replies we scored are committed: the scoring is reproducible exactly, and the
model step is reproducible in procedure.

## What each number means

- **EM / F1:** the official TimeQA scorer's exact match and token F1.
- **Trust score:** +1 for a right answer or a correct "not on record", 0 for "not on record" when an answer
  existed, -1 for a wrong answer. A system that guesses less but no better scores higher here than on EM.
- **Stale answers:** answers that were right for a different period of the same person's timeline. This is
  the mistake a time-aware memory exists to avoid.
- **Paired comparisons:** G1 minus each other arm on the same questions, with bootstrap 95% intervals and
  McNemar's test.

## Runs

| Run | Questions | Status |
|---|---|---|
| `dev1` | 301 dev.hard questions on 75 pages | Scored; used for every design choice |
| `test1` | 1,314 test questions (seeded page sample) plus dev at 6K page parts | Running on Kaggle; scored once from the frozen commit |
