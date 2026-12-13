# Decision log

Each entry says what was decided, why, and what evidence it rests on. Entries are added, never rewritten;
a later entry supersedes an earlier one by saying so.

| When (UTC) | Decision | Why | Evidence |
|---|---|---|---|
| 13 Dec 01:10 | Benchmark is TimeQA hard, all 4,067 test questions, official scorer vendored unchanged | Public, dated answers nobody on the team chose; the scorer is the paper's own | `vendor/timeqa/SOURCE.md`, `src/vigencia/data_pins.py` |
| 13 Dec 01:24 | Read policy fixed on dev with gold facts: overlap ties go to the later start; "after" prefers a fact containing the time, latest start first | Raised the gold-fact read ceiling from 81.8% to 97.1% EM on dev; test was not looked at | `docs/REALITY_SPIKES.md` row 0c |
| 13 Dec 01:33 | Main model backend moves from the free Gemini API to a Kaggle batch (same Gemma 4 26B-A4B weights, Q4_0, llama.cpp) | The free tier allows about 12,400 input tokens a minute; the plan needs tens of millions | Spike 10 |
| 13 Dec 01:43 | Interval logic runs in our read layer after one read per subject | HydraDB returns relation properties only through SelfGraph, not as fields a `WHERE` can compare | Spike 4 |
| 13 Dec 01:55 | Kaggle's AI Models allowance is probed, not used for answers | It is a hosted proxy whose client switches temperature off; mixing backends inside one comparison is not allowed | Spike 13 |
| 13 Dec 02:00 | Vector baseline embeds with BAAI/bge-base-en-v1.5 on the Kaggle GPU (supersedes gemini-embedding-001) | One deterministic pass with no rate limit; a standard open model judges can rerun | `kaggle/cells/03_embeddings.py` |
| 13 Dec 02:00 | Graph arms see only subjects whose pages are in the batch (72 pages on dev1); test extracts all 749 pages | Extraction cost on dev; declared so the dev number is not read as the test setting | `scripts/build_batch.py` |
| 13 Dec 02:05 | Page parts for extraction drop from 12,000 to 6,000 characters for every batch after dev1 | 12K parts hit the 4,096-token reply cap on 3 of 6 pages; 6K parts gave 236 checked facts against 114 on the same pages | Gemini spot check, six dev pages |
| 13 Dec 02:10 | Repeat spells at the same value are kept as a list on one SelfGraph relation | SelfGraph derives one relation id per subject, type and value, so a second spell would overwrite the first | `selfgraph/ids.py` `relation_id`; test `test_two_spells_at_one_team_become_one_relation_that_reads_back_as_two_facts` |
| 13 Dec 02:15 | The code-only graph answer (G1-x) is the primary graph arm; the model-over-facts answer (G1-llm) is secondary | On six dev pages G1-llm got 8 of 24 against 11 of 24, joining several facts or refusing when facts disagreed | Gemini spot check, six dev pages |
| 13 Dec 07:09 | The graph system asks the model to parse a question only when the templates cannot | Templates parse 100% of dev, 96.9% of test.hard but 2.9% of human_test.hard, so human questions rest on the model parse; dev1 sends a model parse for every dev question so its agreement with the templates can be measured | `only_template_parse` counts per split |
| 13 Dec 07:09 | Questions are named by split and id together | All 989 human_test.hard ids repeat test.hard ids; the questions are human rewordings of the same facts | `src/vigencia/question_sets.py` |
| 13 Dec 07:09 | Vector baseline (A1, depth 5, 10, 20) and a BM25 plus vector rank-fusion baseline (A3, depth 10, k=60) are fixed before any test run | Standard dense and hybrid RAG baselines at the BM25 depths | `src/vigencia/arms.py`, `src/vigencia/vectors.py` |
| 13 Dec 07:09 | 8 pages sit in both the dev and test page pools; one (Don Cazayoux) is in the dev1 slice | Found when their paragraphs were embedded twice; test results will also be reported without the 58 test questions on those pages | `vectors.py` `Embeddings.load` |
| 13 Dec 08:05 | A deployed site joins the deliverables: HydraDB plus a FastAPI app in one container, preloaded from the cached extraction, live model only for new pages and unparsed questions | The organisers' submission post asks for a usable deployed product, a harness folder, an open repo and no overtuning | `briefing/PRD.md` sections 17 to 19, `briefing/EVAL_DESIGN.md` section 10 |
