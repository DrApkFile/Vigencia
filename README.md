# Vigencia

**Who held what, and when.** Vigencia turns biographies into dated facts stored in HydraDB and answers
time-scoped questions ("Which team did she play for in 2014?", "What post did he hold before 1998?") with the
fact, its dates and the sentence it came from. When nothing on record covers the time asked about, it says
**not on record** and why, instead of guessing.

| | |
|---|---|
| **Use it** | [vigencia-production.up.railway.app](https://vigencia-production.up.railway.app/): ask a dated question, browse 71 timelines, or paste your own document. It sleeps when nobody has visited for a while, so the first load can take a moment. |
| **Built on** | HydraDB through SelfGraph, which does the real work: valid-time reads, answerable checks, numbered retrieval with citation checks, conflict flags, `known_at`, paths, `insert.text` and its MCP server. The one piece SelfGraph lacked, ending a fact on a date, is proposed upstream as [selfgraph#1521](https://github.com/hydra-db/selfgraph/issues/1521) with a pull request ready. |
| **Headline** | TimeQA hard, official test split, scored once: **29.5 against vector search's 24.1** on the 821 questions whose answer changed over time (p = 0.004), using **a fifth of vector search's model tokens**. Over all test.hard questions, 34.9 against 32.2, which is not significant. A labelled second run that adds the source paragraphs scored **37.0 against 32.2** (p = 0.002). Reading the whole page still scores 37.7. |
| **How hard the test is** | Very, for this model. Handing it the whole Wikipedia page scores 37.7 on test.hard, and the correct page alone 36.8; no system we ran passed 38. The second run reaches 37.0 with 832 model tokens in per question, the first run 34.9 with 202, against the whole page's 2,556 and vector search's 32.2 with 1,079 (test questions, both runs). The whole page still ties or beats Vigencia on accuracy. What Vigencia adds is accuracy close to it with a fraction of the reading per question, the source sentence, and "not on record". |
| **Judge it in 60 seconds** | Five steps on the live site, then where every number lives: [`JUDGING.md`](JUDGING.md). |
| **Rerun it** | `make data`, `make hydradb` (second terminal), `make eval`: replays every recorded model reply, with no key and no GPU ([`benchmark/`](benchmark/README.md)). |
| **Evidence** | Test scored from commit [`ab91b6c`](https://github.com/DrApkFile/Vigencia/commit/ab91b6c) (answers requested from [`a8e0b3e`](https://github.com/DrApkFile/Vigencia/commit/a8e0b3e)); second run from [`e6d0043`](https://github.com/DrApkFile/Vigencia/commit/e6d0043). Per-question records in [`benchmark/evidence/`](benchmark/evidence/), what was fixed before the test in [`PREREGISTRATION.md`](benchmark/PREREGISTRATION.md), every choice with its time in [`DECISIONS.md`](docs/DECISIONS.md). |
| **Who pays** | Compliance, due-diligence and legal teams who must show whether a person held a role on a given date: [section 5](#5-who-needs-this-and-would-they-pay). |

<p>
<img src="docs/img/ask-answer.jpg" width="38%" alt="An answer: Cruzeiro, on record Jan 2003 to Dec 2004, with the source sentence, the timeline around it, SelfGraph's answerable check and the numbered records it cites">
<img src="docs/img/documents-conflict.jpg" width="58%" alt="A pasted profile, an update and an annual report: what was true in 2023, and two sources that disagree about who chaired the board, flagged by SelfGraph">
</p>

*Left: an answer with its dates, its source sentence and how SelfGraph answered. Right: three pasted documents, read by
SelfGraph, with the two that disagree flagged.*

This README goes product first: **what Vigencia does with SelfGraph**, **what it can't do yet**, **what we're
fixing**, **the benchmark**, and **who would pay for it**.

## 1. The product

### Why

A plain retrieval system finds passages that mention the person and the role, then lets a model pick an
answer. Biographies mention every team, office and employer a person ever had, so the passage that comes back
is often about the wrong period, and the model answers with something that was true once. For anyone who must
know whether a fact still holds (a compliance check on a politically exposed person, a reference check, a
newsroom), a confident answer from the wrong year is worse than no answer.

### How it works

1. **Read once.** A model reads each page and lists dated facts (subject, relation, value, start, end), each
   with a quote. Code keeps a fact only if its quote is found in the paragraph it names and its dates parse.
2. **Store in HydraDB, with SelfGraph's own valid time.** Each spell (a stretch of time a fact held) becomes a
   version of a SelfGraph relation that takes effect at its start and is retired at its end. A second spell at
   the same team is a new version of the same relation, so history is kept, never overwritten.
3. **Answer with SelfGraph's reads.** A question is turned into subject, relation and time window, by fixed
   templates or, for other wordings, by the model. SelfGraph's range read returns what was true for that subject
   in the window, and a rule fixed on dev picks which one the question means. No model writes the answer, so it
   can only be a stored fact or "not on record", and it comes with its source sentence and SelfGraph's cited path.

### Why it's fast and cheap

- **Read once, ask many times.** A model reads each page once and the dated facts are reused for every question
  after that. Retrieval pays its reading again on every question.
- **Most questions need no model.** 986 of 1,314 test questions matched a fixed template and were answered by a
  SelfGraph read in about 6 ms. Averaged over all questions the model reads 202 tokens a question, against vector
  search's 1,079 and the whole page's 2,556.
- **Bad facts never get in.** A fact is kept only if its quote is found in the paragraph it names and its dates
  parse, so nothing downstream spends time on it.
- **History is stored, not rebuilt.** A second spell is a new version of the same relation, so a dated question
  is one valid-time read rather than a search through every mention.
- **The benchmark ran on free hardware.** The free Gemini tier allows about 12,400 input tokens a minute and the
  run needed tens of millions, so the model calls ran as a batch on Kaggle's two free T4 GPUs with the same open
  model (Gemma 4 26B-A4B), four requests at once. Every reply is cached, so `make eval` replays them with no key
  and no GPU.

The full table is in [Cost and speed per question](#cost-and-speed-per-question).

### Built on SelfGraph

| SelfGraph feature | What Vigencia does with it |
|---|---|
| Valid time: `event_time`, range reads (`valid_from`, `valid_to`), `as_of` | Every answer: what held in the question's window ([`native_store.py`](src/vigencia/native_store.py)) |
| Relation versions and retirement | Repeated spells (left a club, came back) stay as versions of one relation |
| `check_answerable` | Says, without a model, which terms of the question the graph held at that time |
| `retrieve(numbered=True)` and `check_citations` | The numbered records behind an answer, and a check that the answer cites the right one |
| Point-in-time reads plus a range read | "What changed between two years": started, ended, held throughout, came and went |
| `neighbors` and `find_path` | The person's connections in a given year, and how two people in a document are linked |
| `insert.text` with SelfGraph's own extraction and a schema | **Documents:** paste a profile, report or contract and SelfGraph reads it into dated facts in its own namespace ([`app/documents.py`](app/documents.py)) |
| `contradiction="warn"` with schema caps, and the conflicts `retrieve` reports | **Documents:** a second document that disagrees ("two chairs of one board in 2021") is kept and flagged, not silently overwritten |
| `known_at` (when the graph learned a fact) | **Documents:** "what did we know before the update arrived", next to "what was true in that year" |
| `check_answerable`, `retrieve(numbered=True)`, `check_citations` | **Documents:** ask a question; the model answers only from the numbered records and must cite them, or says "Not on record" |
| SelfGraph's MCP server (`selfgraph mcp`) | `make mcp` lets an AI assistant query Vigencia's graph read only (below) |

![What changed for Rivaldo between 2001 and 2005: what started, what ended, what came and went, from SelfGraph's point-in-time reads](docs/img/what-changed.jpg)

Moving the dates into SelfGraph cost nothing measurable: on dev its read gave the same answer as the earlier
code read on 295 of 301 questions, and on test.hard it scored 34.6 against 34.9 (run `native1`, below). A read
takes 6 ms at the median and 20 ms at the 90th percentile.

### Documents: bring your own text

The **Documents** section of the site works on text you paste (up to 6,000 characters, 6 a visitor an hour),
with SelfGraph doing the reading, storing and checking. Three made-up samples show the full loop: a profile, an
update that ends a role, and an annual report that disagrees with both. For each document you get:

- **Dated facts** with the source they came from, including roles that ended.
- **A year view:** what held in a chosen year, and what the graph knew before a later document arrived.
- **Conflicts:** facts that can't both be true (one chair per board) are flagged in red with both sources.
- **Ask:** an answer that cites its records, SelfGraph's answerable verdict and its citation check, or "Not on record".
- **Connections:** how two people are linked, as a path drawn by SelfGraph.

The live model is Gemma 4 26B on Google's free tier, with Gemini 2.5 Flash-Lite as a fallback when Gemma is
busy. When the host sets `GROQ_API_KEY`, Groq is a last backup if both are busy (Llama 3.3 70B, or GPT-OSS if the account can't use Llama). Each reading
names the model that did it. Groq is for the live site only: no scored number uses it. Documents are kept until
the site restarts.

### Ask the graph from an AI assistant (MCP)

`make mcp` starts SelfGraph's own MCP server over the running site's graph, read only and pinned to one
namespace, so an assistant such as Cursor, or any other MCP client, can call `retrieve`, `check_answerable`,
`find_entities`, `neighbors`, `find_path`, `graph_diff` and `check_citations` but can't change anything.
Start `make site` first, then add this to the assistant's MCP settings (use your clone's path):

```json
{
  "mcpServers": {
    "vigencia": {
      "command": "make",
      "args": ["-s", "-C", "/path/to/vigencia", "mcp"]
    }
  }
}
```

`VIGENCIA_MCP_NAMESPACE` picks another graph, such as `doc-<id>` for a pasted document. Checked with the MCP
Python client: 10 tools listed, no write tools, and `check_answerable` with `as_of` answered from the graph.

## 2. What it can't do yet

- **SelfGraph can't end a fact on a date.** SelfGraph 0.3.1 ends a relation only when another one supersedes it.
  Biographies need facts that simply end ("she left the board in 2004") and roles that overlap, so Vigencia's
  `end_relations` retires a relation with no successor through SelfGraph's own retirement code; every later read
  (`as_of`, ranges, neighbours, answerable) then respects the end. It reaches SelfGraph internals, so the version
  is pinned. SelfGraph's extraction has a start time but no end time either, so the benchmark pages are read by
  our own prompt, and for pasted documents the schema asks for the end year as a property that `end_relations`
  applies. SelfGraph's `diff` lists what was written to the graph in a window rather than what was true then, so
  the "what changed" view uses valid-time reads; `diff` is still open to assistants through the MCP server.
- **Most misses are "not on record".** Of the 850 test.hard questions that have an answer,
  Vigencia got 246 right, 210 wrong, and said "not on record" on 394: the reading step didn't pull that fact
  from the page, or the question's parse didn't match how it was stored. No model writes the answer, so a fact
  that isn't in the graph can't be answered. The questions are hard for this model
  either way: handing it the correct page (A5) scored 36.8.
- **On accuracy it doesn't beat reading the whole page.** On test.hard the whole page scored 37.7 against
  Vigencia's 34.9, and vector search's 32.2 is within the margin of Vigencia's. Its clear win is on answers that
  changed over time (below). The labelled second run closes most of the gap (37.0), but at the cost of more
  wrong answers.
- **Reworded questions and the trust score lag.** On the 313 human rewordings it scored 25.9 against vector
  search's 31.6, because the fixed templates don't fit them and the model's parse decides what the graph reads.
  Its trust score (9.1) was below every retrieval baseline, and its wrong-answer rate was higher.
- **The free model is sometimes busy.** The live site runs on Google's free tier, which often answers "busy".
  It falls back to Gemini 2.5 Flash-Lite, then to Groq when the host sets a key; each reading names its model.
- It answers the 41 kinds of relation its question templates cover (teams, offices, employers, schools, awards
  and more). Anything else is "not on record".
- The test run covers a seeded sample of 1,314 of the 4,067 test questions, for time; see the preregistration.
- One model only. Results may differ with another model.
- Documents: SelfGraph's extraction varies from run to run, so an update may not always record an end year, and a
  name sometimes comes out as "board of X" rather than X. Every fact shows its source so this can be checked.
- People and documents added on the site last until the site restarts (HydraDB 0.5.0's local store, `docs/REALITY_SPIKES.md`).

## 3. What we're fixing

- **End dates in SelfGraph itself.** We proposed the missing piece upstream as
  [hydra-db/selfgraph#1521](https://github.com/hydra-db/selfgraph/issues/1521): `relations.end(id, at=...)`
  retires the current version on a date with no successor, keeping its history, and frees its `max_count` slot.
  A pull request is ready, in Python and TypeScript with tests that pass SelfGraph's own checks. SelfGraph's
  contributing guide asks for a maintainer's approval on the issue first, so it opens once that comes. When it
  lands, Vigencia drops its internal workaround and the pinned version.
- **Facts the reading missed: a second, labelled run.** G1+ gives the same model the graph's dated facts for the
  question's subject and relation, plus the paragraphs those facts came from, so a fact the reading step missed
  can still be found next to the ones it caught. It was fixed before any of its answers existed and is reported
  next to the first test run, never in place of it (decision log, 14 Dec 09:30 and 13:00). **Result:** 37.0 on
  test.hard, ahead of vector search by 4.8 points (95% CI 1.7 to 7.9, McNemar p = 0.002) and level with reading
  the whole page (37.7). It did not help on dev (30.2 against G1's 31.2 on the same slice), and it gives more
  wrong answers than G1. Details under Results, run `test2`.

## 4. The benchmark

### Read these before trusting the tables

- **Test was scored once, then one labelled second run.** The first run (`test1`) was scored once, from a commit
  fixed before any test answer existed; nothing was tuned on test. The second run (G1+) was named in advance as the
  fallback and fixed before its answers existed, but it is a second look at the same test questions, so its
  numbers are less clean than the first run's. Dev did not predict its gain.
- **Against vector search, the first run is a tie overall** (+2.7, 95% CI -0.4 to 5.9). The clear wins are on
  answers that changed over time, and, for the second run, overall.
- **Reading the whole page still scores higher** (37.7). Vigencia's case is the answers that changed, the cost,
  the sources and the refusals, not top exact match.
- **"Not on record" counts as right when no answer exists** (151 of the 1,001 test.hard questions), and Vigencia
  is worse than retrieval there: it said so on 68.2% of them against vector search's 78.8%, because it more often
  returns a fact the graph holds for that person.
- **A sample, not the whole split:** 1,314 of the 4,067 test questions, drawn with a fixed seed, for time.
- **The templates fit the benchmark's wording.** 986 of 1,314 test questions matched a fixed template. The human
  rewordings mostly didn't, and Vigencia loses on them (25.9 against 31.6).
- **The vector baseline is plain:** bge-base embeddings over passages, top 10, no reranker. A stronger retriever
  could close the gap.
- **The model is quantised** (Gemma 4 26B-A4B, Q4_0, on Kaggle). A fresh run won't match reply for reply;
  `make eval` replays the cached replies, which is where every table comes from.
- **The benchmark pages were read with our own prompt**, not SelfGraph's extraction, because that has no end
  date. Documents on the site use SelfGraph's own extraction.
- **5 pages sit in both the dev and test pools.** Dropping them changes nothing (figures below).
- **One fix came after the test answers arrived and before any score existed:** how the scorer reads the
  rewordings' timelines. It changes one stale count (decision log, 14 Dec 08:20).
- **Cost is in tokens and seconds, not money.** Everything ran on an open-weight model on free GPUs, so we put no
  price on it.

### Results

TimeQA hard (Chen et al., 2021), official scorer, the same model behind every system (Gemma 4 26B-A4B, Q4_0,
temperature 0, on Kaggle's free T4s).

**Test (1,314 questions: a seeded sample of 1,001 test.hard questions and the 313 human rewordings on the same
pages, scored once from commit [`ab91b6c`](https://github.com/DrApkFile/Vigencia/commit/ab91b6c); the test answers were requested from [`a8e0b3e`](https://github.com/DrApkFile/Vigencia/commit/a8e0b3e)):** reading the whole page beat Vigencia, as it did on dev.

| System | Exact match, test.hard | Exact match, reworded | Trust score | Wrong answers | Stale answers |
|---|---|---|---|---|---|
| Vigencia (G1) | 34.9 | 25.9 | 9.1 | 24.7% | 5.1% |
| Whole page in the prompt (A4) | 37.7 | 35.1 | 11.9 | 25.5% | 5.5% |
| Vector search, top 10 (A1k10) | 32.2 | 31.6 | 13.4 | 18.4% | 2.7% |
| Vector and keyword fused, top 10 (A3k10) | 30.4 | 30.7 | 11.6 | 19.1% | 3.3% |
| Keyword search, top 10 (A2k10) | 26.4 | 26.2 | 14.2 | 11.9% | 1.8% |
| Model alone (A0) | 15.1 | 15.0 | 15.1 | 0.0% | 0.0% |
| Graph, ignoring dates (G0, control) | 12.2 | 16.6 | -56.0 | 68.2% | 16.7% |
| Graph, shuffled dates (GR, control) | 15.5 | 15.0 | -20.0 | 36.5% | 13.4% |
| Vigencia on SelfGraph's own reads (G1sg, run `native1`) | 34.6 | 25.9 | | | |
| Vigencia plus source paragraphs (G1+, second run `test2`) | 37.0 | 27.2 | 7.9 | 28.7% | 4.6% |

**Second run, G1+ (run `test2`, a labelled later run, decision log 14 Dec 09:30 and 13:00).** Named before the
first test run as the fallback if H1 failed, and fixed before any of its answers existed: the same model, prompt
and settings answer from the graph's dated facts for the question's subject and relation plus the paragraphs
those facts came from. Questions whose subject the graph doesn't hold stay "not on record" with no model call
(141 of 1,314). Two copies raced, Kaggle and the Gemini API; Kaggle finished every request first (14 Dec 13:56
UTC), so it is the one scored, and the API copy was stopped at 242 of 1,173 and never read. On test.hard:

- **Vector search:** G1+ is 4.8 points ahead (95% CI 1.7 to 7.9; right on 145 it missed, wrong on 97 it got,
  McNemar p = 0.002). That is just under the 5-point line written for H1, with the CI above 0.
- **Whole page:** level, 0.7 points behind (CI -3.7 to 2.1).
- **First run (G1):** 2.1 points ahead (CI -0.3 to 4.4), not significant.
- **Answers that changed over time (821):** 31.9 against vector search's 24.1 (138 against 74, p < 0.001), and
  level with the whole page's 32.0.
- **What it costs:** more wrong answers (28.7% against G1's 24.7% and vector search's 18.4%) and a trust score of
  7.9, below vector search's 13.4 (CI of the gap -10.4 to -0.6). On the 313 rewordings it scored 27.2, behind
  vector search by 4.5 (CI -9.0 to 0.3).
- **Dev did not predict it:** on the same dev slice it scored 30.2 against G1's 31.2.

Files: [`benchmark/evidence/test2/`](benchmark/evidence/test2/), with the changed-answer comparison in
`summary.json`.

The G1sg row is a labelled later run (decision log, 14 Dec 11:15): the same timelines and cached replies, read
through SelfGraph's valid time, which is how the site answers now. It differs from G1 on 5 of 1,001 test.hard
questions. Trust score, wrong and stale answers are on test.hard. The preregistered pass lines, on test.hard unless noted:

- **H4, whole page:** it beat Vigencia by 2.8 points (95% CI -0.3 to 5.9) and by 4.3 over all 1,314 questions
  (CI 1.7 to 7.1). Vigencia's stale-answer rate is slightly lower (5.1% against 5.5%), not a clear win.
- **H1, vector search:** not met. Vigencia was 2.7 points ahead (CI -0.4 to 5.9); the line was 5 points with
  the CI above 0.
- **H2, reworded questions:** not met. Vigencia lost to vector search by 5.8 points (CI 1.0 to 10.5). Almost
  none of the rewordings fit the fixed templates, so their parsing falls to the model, and the graph reads only
  what that parse names.
- **H3, the dates do the work:** met. Vigencia beat the same graph with dates ignored by 22.7 points
  (CI 19.9 to 25.7) and with dates shuffled by 19.4 (CI 16.5 to 22.4).
- **H6, trust:** not met. Its trust score was below every retrieval baseline (keyword search 14.2), and its
  wrong-answer rate was higher.

**Where Vigencia wins: answers that changed over time.** On the 821 test.hard questions whose subject held
another value for the same relation at another time (the "conflict set", fixed before the run), Vigencia scored
29.5 against vector search's 24.1. It was right on 133 questions vector search got wrong, and wrong on 89 it got
right (McNemar p = 0.004). Over all test.hard questions the gap shrinks to 2.7 and is not significant. Reading the
whole page scored 32.0 on that set. These figures are in
`benchmark/evidence/test1/test/changed_answers.json`, written by `make eval`.

Handing the model the correct page (A5) scored 36.8 on test.hard; 53 of its 1,314 replies were missing and count as wrong. Vigencia did beat keyword search by 8.5 points (CI 5.3 to 11.7), the fused search by 4.5 (CI 1.4 to 7.6) and
the model alone by 19.8. Without the 5 pages that sit in both the dev and test pools (1,283 questions left) the
picture is the same: Vigencia 33.0, vector search 32.4, whole page 37.1. The same batch scored the dev slice
again with the new extraction settings: Vigencia 31.2, whole page 39.2, vector search 32.6.

One fix was made after the test answers arrived and before any test score existed: the scorer crashed reading
the rewordings' timelines from a file with no dates, so it now reads them from `annotated_test.json`. It
changes only the stale count for reworded questions (decision log, 14 Dec 08:20). Every file is in
[`benchmark/evidence/test1/`](benchmark/evidence/test1/); the k5 and k20 retrieval rows there are empty
because only depth 10 ran on test.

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

### Accuracy by kind of question

Test.hard, exact match in percent, 1,001 questions. Written by `make eval` to
[`benchmark/evidence/test1/test/by_type.json`](benchmark/evidence/test1/test/by_type.json).

| Kind of question | Questions | Vigencia (G1) | Second run (G1+) | Whole page | Vector search | Keyword search |
|---|---|---|---|---|---|---|
| All | 1,001 | 34.9 | 37.0 | 37.7 | 32.2 | 26.4 |
| **Answer changed over time** | 821 | **29.5** | **31.9** | 32.0 | 24.1 | 16.1 |
| Answer never changed | 29 | 13.8 | 13.8 | 13.8 | 17.2 | 6.9 |
| No answer exists | 151 | 68.2 | 68.9 | 72.8 | 78.8 | 86.1 |
| Sports team | 273 | 46.2 | 43.6 | 50.9 | 34.8 | 28.2 |
| Position held | 160 | **30.6** | 28.8 | 27.5 | 21.2 | 19.4 |
| Employer | 110 | 22.7 | **31.8** | 25.5 | 20.9 | 16.4 |
| School | 93 | 35.5 | 36.6 | 38.7 | 37.6 | 35.5 |
| Spouse | 45 | **68.9** | **68.9** | 46.7 | 48.9 | 28.9 |
| Every other kind | 320 | 26.6 | 32.8 | 34.1 | 35.3 | 28.8 |

Vigencia is strongest where dates decide the answer: spouses, posts held and answers that changed, where it beats
vector search by 20, 9 and 5 points. Its weak spots are questions with no answer, where it returns a fact from a
nearby year, and the long tail of rarer relations, where the reading step catches less. The 29 never-changed
questions are too few to read much into.

### Cost and speed per question

Test questions, Kaggle's two T4s running four requests at once, so times are indicative. Vigencia reads each page
once, then answers most questions with no model call at all.

| System | Model tokens in per question | Model tokens out | Time per question, median (90th pct) |
|---|---|---|---|
| Vigencia, question matched by a template (986 of 1,314) | 0 | 0 | 6 ms SelfGraph read (20 ms) |
| Vigencia, question parsed by the model (328 of 1,314) | 808 | 65 | 4.7 s (5.1 s) plus the read |
| Vigencia, averaged over all questions | 202 | 16 | |
| Vigencia plus source paragraphs (G1+, run `test2`), averaged | 832 | 21 | 2.9 s (4.7 s) per answer call |
| Vector search, top 10 (A1k10) | 1,079 | 5 | 4.1 s (5.2 s) |
| Vector and keyword fused (A3k10) | 1,080 | 5 | 4.1 s (5.8 s) |
| Whole page in the prompt (A4) | 2,556 | 5 | 3.6 s (6.1 s) |
| Model alone (A0) | 101 | 4 | 3.1 s (4.0 s) |

Reading the pages is a one-off cost: 2,094 tokens in and 1,877 out per page part (549 parts for the 255 test
pages), about 871 in and 783 out per test question if spread over them, and 71 s per part at the median. That is
paid once per document, however many questions follow; retrieval pays its tokens on every question. Vector
search also needs the passages embedded once (bge-base). `make eval` recomputes this table from the cached replies into
[`benchmark/evidence/test1/test/cost_latency.json`](benchmark/evidence/test1/test/cost_latency.json).

## 5. Who needs this, and would they pay

### Who

People whose job is to say whether someone held a role **on a given date**, and to show where that came from:

- **KYC and AML analysts** at banks, fintechs and payment companies, screening customers and their directors for
  politically exposed persons (PEPs). In the EU, a firm must keep treating a PEP who has left office as higher
  risk for at least 12 months after they leave (AML Directive 2015/849, Article 22), so the date someone left a
  post changes how the customer is handled.
- **Due-diligence and background-check firms** checking board seats, directorships and employment history for
  deals, suppliers and senior hires.
- **Legal and audit teams** asking who was director, officer or signatory when a contract was signed or a filing
  made.
- **Newsrooms and fact-checkers** checking "she was minister when this happened".

### The pain

The answer is in their documents, spread across years: CVs, registry extracts, board minutes, annual reports,
news. A search finds every mention of the person and the post, and an assistant picks one, often from the wrong
year. On the 821 benchmark questions whose answer changed over time, vector search with the same model got 24.1%
right. And an answer without its date and source sentence can't go into a case file, so the analyst rechecks it
by hand anyway.

### What they use now, and the gap

- **Commercial PEP and sanctions databases** (for example LSEG World-Check, Dow Jones Risk & Compliance,
  ComplyAdvantage): curated lists of who holds which public role. They cover the people on their lists, not the
  customer's own documents, and they don't explain a disagreement between two of those documents.
- **Web search, company registries and spreadsheets:** slow, and the date logic lives in the analyst's head.
- **General AI assistants:** fast, but they answer from whichever passage they found and rarely say "not on record".

### The wedge

Point-in-time role checks over the customer's own documents. Paste a CV, a registry extract or minutes, and ask
"was she on the board in March 2021?". Vigencia answers with the dated fact and its sentence, flags two sources
that disagree, shows what was known before a later update arrived, and says "not on record" when nothing covers
the date. Three things fit regulated buyers:

- **Every answer can be audited:** the source sentence, the numbered records and SelfGraph's citation check.
- **It is cheap per question:** most questions are a 6 ms graph read with no model call. Averaged, 202 model
  tokens a question against 1,079 for vector search, and the reading is paid once per document.
- **It runs on open weights:** the benchmark ran on Gemma on two free T4 GPUs, and HydraDB runs locally, so the
  documents can stay inside the customer's network.

### Pricing we would test

Hypotheses to test with the first customers. Nobody has paid these prices.

| Plan | For | Price to test |
|---|---|---|
| Analyst | One investigator or compliance analyst, web app | $49 a month per seat, up to 1,000 documents |
| Team | A compliance or due-diligence team: shared document sets, export of answers with sources | $199 a month for 5 seats, then $39 a seat |
| API | KYC and onboarding platforms adding point-in-time checks | About $0.01 per checked question, plus reading per page |
| Private install | Banks that can't send documents out | Annual licence, open-weight model on their own hardware |

The API price has room because most answers need no model call; the reading cost per page is the number to watch.

### First customers we would approach

1. **Fintechs and payment companies** that onboard business customers and must check their directors and any PEP
   links, often with small compliance teams.
2. **Boutique due-diligence and background-screening firms,** whose analysts already write dated reports with
   sources.
3. **Fact-check desks,** as design partners for reading quality on news text.

### What is not proven

- No customer has used Vigencia, and nobody has paid for it.
- The benchmark is Wikipedia biographies. Registry extracts, minutes and CVs are messier, and reading quality on
  them is untested.
- "Not on record" means "not found in what was read", not "never true": on test.hard the reading missed the fact
  behind 394 of the 850 questions that had an answer.
- Two people with the same name across documents aren't reliably told apart yet.
- Pasted text only, up to 6,000 characters. No PDF upload, accounts or audit log yet, and documents last until the
  site restarts.

## Run it yourself

```
make data      # TimeQA at its pinned commit, checked against pinned hashes
make hydradb   # HydraDB 0.5.0 on 127.0.0.1:7687 (second terminal)
make eval      # replays the cached replies and rewrites benchmark/evidence
make site      # the site on http://localhost:7860 (GEMINI_API_KEY enables free-form questions, adding people and Documents)
make mcp       # SelfGraph's MCP server over the site's graph, read only, for an AI assistant
make test lint
```

## A note on history

Work started a few hours before the official start (first commit 13 Dec 01:26 UTC; the event opened at
03:30 UTC). Commit dates are left exactly as they were made. Every choice and its evidence is in
[`docs/DECISIONS.md`](docs/DECISIONS.md).

## License

MIT for this repo's code. The vendored TimeQA scorer keeps its BSD 3-Clause license. Page text shown on the
site comes from Wikipedia through TimeQA, under CC BY-SA.
