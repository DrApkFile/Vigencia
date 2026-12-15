# Judging Vigencia

## 60 seconds

1. Open [vigencia-production.up.railway.app](https://vigencia-production.up.railway.app/). The first load can
   take a moment if nobody has visited for a while.
2. Under **Ask**, press the suggested question *Which team did the player Rivaldo belong to in May 2004?* The
   answer is **Cruzeiro**, with its dates, the sentence it came from, the timeline around it, SelfGraph's
   answerable check and the numbered records the answer cites.
3. Ask *Which team did the player Guillermo Ochoa belong to in 1995?* The answer is **Not on record**: he has
   facts of that kind, but none covers 1995, so Vigencia says so instead of guessing.
4. Under **Documents**, press **Sample profile**, then **Read with SelfGraph**. Do the same with **Sample update**
   and **Sample report that disagrees**. SelfGraph reads each into the graph, shows what was true on a date, and
   flags the two sources that disagree about who chaired the board. The samples are made up.
5. Read the **Headline** row at the top of the [README](README.md).

What that row says, plainly: on the 821 test questions whose answer changed over time, Vigencia scored 29.5
against vector search's 24.1 (p = 0.004) with a fifth of its model tokens. Over all test.hard questions it is
34.9 against 32.2, which is not significant, and reading the whole page still scores 37.7. A labelled second run
that adds the source paragraphs scored 37.0 against 32.2 (p = 0.002).

## Five more minutes

- **What SelfGraph does in it:** [Built on SelfGraph](README.md#built-on-selfgraph).
- **Why it's fast and cheap,** and the full [cost and speed table](README.md#cost-and-speed-per-question).
- **What to distrust first:** [Read these before trusting the tables](README.md#read-these-before-trusting-the-tables)
  and [What it can't do yet](README.md#2-what-it-cant-do-yet).
- **The upstream fix:** issue [selfgraph#1521](https://github.com/hydra-db/selfgraph/issues/1521) and the fix on
  [this branch](https://github.com/DrApkFile/selfgraph-fork-/tree/feat/relation-end-1521), in Python and
  TypeScript with tests. The pull request opens once a maintainer approves the issue.
- **Evidence:** per-question records in [`benchmark/evidence/`](benchmark/evidence/), what was fixed before the
  test in [`PREREGISTRATION.md`](benchmark/PREREGISTRATION.md), and every choice with its time in
  [`DECISIONS.md`](docs/DECISIONS.md).

## Rerun every number

```
make data      # TimeQA at its pinned commit, checked against pinned hashes
make hydradb   # HydraDB on 127.0.0.1:7687, in a second terminal
make eval      # replays every recorded model reply; no key and no GPU
```

`make eval` rewrites `benchmark/evidence/`. Scores come back identical; only read times vary with the machine.
