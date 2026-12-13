# Vigencia

**Who held what, and when.** Vigencia turns biographies into dated facts stored in HydraDB and answers
time-scoped questions ("Which team did she play for in 2014?", "What post did he hold before 1998?") with the
fact, its dates and the sentence it came from. When nothing on record covers the time asked about, it says
**not on record** and why, instead of guessing.

- **Try it:** [vigencia-production.up.railway.app](https://vigencia-production.up.railway.app/). It sleeps when nobody has visited for a while, so the first load can take a moment
- **Check the numbers:** [`benchmark/`](benchmark/README.md) replays every recorded model reply, with no key and no GPU
- **What was fixed before the test run:** [`benchmark/PREREGISTRATION.md`](benchmark/PREREGISTRATION.md)

## Why

A plain retrieval system finds passages that mention the person and the role, then lets a model pick an
answer. Biographies mention every team, office and employer a person ever had, so the passage that comes back
is often about the wrong period, and the model answers with something that was true once. For anyone who must
know whether a fact still holds (a compliance check on a politically exposed person, a reference check, a
newsroom), a confident answer from the wrong year is worse than no answer.

## How it works

1. **Read once.** A model reads each page and lists dated facts (subject, relation, value, start, end), each
   with a quote. Code keeps a fact only if its quote is found in the paragraph it names and its dates parse.
2. **Store in HydraDB.** The facts go into HydraDB through SelfGraph as a graph: person, relation, value, with
   every spell (start and end) kept on the relation, so a second spell at the same team doesn't overwrite the first.
3. **Answer by code.** A question is turned into subject, relation and time window, by fixed templates or, for
   other wordings, by the model. Code reads the subject's facts back from HydraDB and picks the one whose spell
   covers the window, by a rule fixed on dev. No model writes the answer, so it can only be a stored fact or
   "not on record", and it always comes with its source sentence.

## Results

TimeQA hard (Chen et al., 2021), official scorer, the same model behind every system (Gemma 4 26B-A4B, Q4_0,
temperature 0, on Kaggle's free T4s).

**Test:** being scored from the preregistered commit. This section is written only from that run's
`benchmark/evidence/test1/` files.

**Dev (301 questions, used for every design choice):**

| System | Exact match | Trust score | Stale answers |
|---|---|---|---|
| Vigencia (G1) | 30.9 | 9.3 | 5.3 |
| Whole page in the prompt (A4) | 39.2 | 11.0 | 9.0 |
| Keyword search, top 10 (A2k10) | 24.3 | 10.0 | 3.7 |
| Model alone (A0) | 15.3 | 15.0 | 0.0 |
| Graph, ignoring dates (G0, control) | 15.6 | | |
| Graph, shuffled dates (GR, control) | 14.0 | | |

On dev, Vigencia beat keyword search and the model alone on exact match, and lost to reading the whole page
by 8.3 points (95% CI 2.3 to 14.3). Its trust score did not beat the baselines. The controls show that the
dates are what make the graph work: shuffling them or ignoring them costs about 15 points. Trust score: +1 for
a right answer or a correct "not on record", 0 for "not on record" when an answer existed, -1 for a wrong answer.

## Run it yourself

```
make data      # TimeQA at its pinned commit, checked against pinned hashes
make hydradb   # HydraDB 0.5.0 on 127.0.0.1:7687 (second terminal)
make eval      # replays the cached replies and rewrites benchmark/evidence
make site      # the site on http://localhost:7860 (GEMINI_API_KEY enables free-form questions and adding people)
make test lint
```

## Limits

- It answers the 41 kinds of relation its question templates cover (teams, offices, employers, schools, awards and more).
  Anything else is "not on record".
- The test run covers a seeded sample of 1,314 of the 4,067 test questions, for time; see the preregistration.
- One model only. Results may differ with another model.
- Extraction is only as good as the model's reading: a fact the model misses is "not on record", never guessed.
- People added on the site last until the site restarts (HydraDB 0.5.0's local store, `docs/REALITY_SPIKES.md`).

## A note on history

Work started a few hours before the official start (first commit 13 Dec 01:26 UTC; the event opened at
03:30 UTC). Commit dates are left exactly as they were made. Every choice and its evidence is in
[`docs/DECISIONS.md`](docs/DECISIONS.md).

## License

MIT for this repo's code. The vendored TimeQA scorer keeps its BSD 3-Clause license. Page text shown on the
site comes from Wikipedia through TimeQA, under CC BY-SA.
