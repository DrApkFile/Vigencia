# Vigencia

Time-aware answers on HydraDB. Vigencia turns biographies into a dated knowledge graph (HydraDB through
SelfGraph) and answers "who held what, and when" questions with the dated fact and the sentence it came from,
or says "not on record" when nothing covers that time.

**Status: work in progress for the Prove It hackathon (13 to 15 Dec 2026). No results are reported yet.**
Numbers will appear here only once they come from a recorded run that `make eval` replays.

## Benchmark

TimeQA hard, official test split (test.hard and human_test.hard), scored with the paper's own scorer
(vendored unchanged in `vendor/timeqa`). Every model reply is cached, so `make eval` reruns every number
with no key and no GPU. The design, arms and decision log are in `docs/`.

## A note on history

Work started a few hours before the official start (first commit 13 Dec 01:26 UTC; the event opened at
03:30 UTC). Commit dates are left exactly as they were made.

## License

MIT for this repo's code. The vendored TimeQA scorer keeps its BSD 3-Clause license.
