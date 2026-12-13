# Preregistration: test run 1

Written 13 Dec 2026, about 19:30 UTC, while the test batch (`test1`) runs on Kaggle and before any of its
answers exist. The code that scores it is frozen at the commit that adds this file. Anything changed after
the test answers come back is a new, labelled run (`test2` and so on), and every run stays published.

## What is measured

- **Benchmark:** TimeQA hard (Chen et al., 2021), repo commit `38b05989`, scored with the paper's own scorer,
  vendored unchanged in `vendor/timeqa`. "not on record" is mapped to the empty string before scoring, which is
  what TimeQA expects for an unanswerable question.
- **Test set:** a seeded whole-page sample of the test split. Pages are taken in seed-1337 order until at least
  1,000 test.hard questions are covered, and the human_test.hard rewordings on those pages are added:
  1,314 questions in all. Why a sample: one Kaggle run of every arm on all 4,067 questions does not fit the
  time left (decision log, 13 Dec 18:40).
  Backup, fixed on 13 Dec at 20:00 before any test answer existed: if Kaggle's GPU queue leaves too little time
  for that run, the first 124 pages of the same order (500 test.hard questions, 664 in all) are run instead, as
  batch test1s, and scored the same way. The README says which one was run.
  Second fallback, fixed on 13 Dec at 23:15 before any test answer existed: if the Kaggle run has not started by
  Mon 14 Dec 13:30 UTC, it is cancelled and the test part of that backup sample is answered by the same model
  through the Gemini API instead (batch test1s-api, decision log). Every arm runs the same way, so the test
  comparison is unchanged; the test numbers are not on exactly the same serving setup as dev, and the README says so.
- **Dev set, scored again in the same batch:** the 301-question dev1 slice, re-extracted with 6,000-character
  page parts (as every batch after dev1), and with the vector arms that dev1 lacked.
- **Model:** Gemma 4 26B-A4B instruction-tuned, Q4_0, llama.cpp b13209 on Kaggle's 2x T4, temperature 0,
  the same for every arm and every step (extraction, question parsing, answers).

## Arms

| Arm | Context the model gets |
|---|---|
| A0 | The question only |
| A1k10 | Top 10 paragraphs by vector similarity (BAAI/bge-base-en-v1.5) over every page in the split |
| A2k10 | Top 10 paragraphs by BM25 over every page in the split |
| A3k10 | BM25 and vector lists fused by reciprocal rank (k = 60), top 10 |
| A4 | The whole page BM25 ranks first |
| G1 | Ours: the dated facts HydraDB holds for the question's subject and relation, read for the question's time window by code. No model writes the answer |
| G0 | Control: G1's facts with the time window ignored (latest start wins) |
| GR | Control: G1's facts with their dates shuffled among the subject's facts, seed 1337 |

Every model-answered arm has the same answer prompt and the same instruction to say "not on record" when its
context lacks the answer. Retrieval depth 10 for A1 and A3 was fixed on 13 Dec 07:09 without dev tuning,
because the vector arms first run in this batch. The graph reads only the sampled pages it extracted, while the
retrieval arms search every page in the split's pool; that gives the graph a smaller search space for the
subject and is declared here for that reason.

## Metrics

All computed by `benchmark/scripts/run_eval.py`, per arm and per split (test.hard, human_test.hard):

- **EM and F1** on the official scorer (headline).
- **Trust score:** +1 for a right answer or "not on record" on an unanswerable question, 0 for "not on record" on
  an answerable one, -1 for a wrong answer. Reported beside EM so that abstaining can't pass for accuracy.
- **Wrong-answer rate, stale-answer rate** (an answer that was right for another period of the same timeline),
  **abstention precision and recall.**
- **Paired comparisons of G1 against every arm:** bootstrap 95% CI on the EM difference (10,000 resamples,
  seed 1337) with McNemar's exact test, and a bootstrap 95% CI on the trust-score difference. The trust CI
  was added on 13 Dec at 19:20 UTC, before the test answers existed; it changes no EM number.
- Everything again **without the questions on pages that sit in both the dev and test pools:** 8 pages in the
  full split, of which 5 (31 questions) fall in this sample.

## Pass lines, fixed now

- **H1 (headline):** G1 EM on the sampled test.hard questions is at least 5 points above A1k10, and the CI
  on the difference excludes 0.
- **H2 (reworded questions):** G1 EM beats the best of A1k10, A2k10 and A3k10 on human_test.hard, CI excludes 0.
- **H3 (the dates do the work):** G1 beats G0 by at least 5 EM points and beats GR, CIs exclude 0.
- **H4 (honesty line):** A4 is reported. If A4 matches or beats G1, the README says so first, and the claim
  becomes what the numbers support (for example: fewer stale answers, a cited dated fact, a refusal rule
  instead of a guess, and fewer tokens per question).
- **H6 (trust):** G1's trust score beats the best of A1k10, A2k10 and A3k10, CI excludes 0, and its
  wrong-answer rate is lower.

What dev already shows, so nobody is surprised: on dev1, G1 beat A0 and A2k10 on EM (CIs exclude 0) and lost
to A4 by 8.3 points (CI -14.3 to -2.3). On trust it did not beat A2k10 or A4 (CIs include 0). H1 and H2 were
never tested on dev, because dev1 has no vector arm.

## What was not done, and why

- **Not every test question:** see the sample above. The design asked for all 4,067.
- **No second model:** dropped for time; the README does not claim the result holds for other models.
- **No G1+ fallback run:** it would be a new, labelled run only if H1 fails, and there may not be time.
- **Template coverage was counted on test:** on 13 Dec the question templates were run over the test
  questions to count how many they parse (96.9% of test.hard, 2.9% of human_test.hard), to size the batch.
  Only the counts were read, and nothing was changed because of them. Questions the templates miss are parsed
  by the model, for every graph arm alike.
- **The question ids' Wikidata property and gold page are never read** by the graph or any arm. The id only
  names the question.

## The rules this run follows

Every choice was made on dev only, the test run happens once from the frozen commit, every arm gets the same
model and handling, and every run stays published, including worse ones. The full list is in the design's
section 10, and every choice with its evidence is in `docs/DECISIONS.md`.
