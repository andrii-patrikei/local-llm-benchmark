# Eval movement_v1_20261228-122122_small_lora_20261228-1203  (20261228-122122)

Set: `movement_v1`, 12 of 12 items, 1 repeat(s). Agent args: `--script-threads 4 --no-review --timeout 120`.
Coder prompt: coder_agent_v6.3.md, code: {'commit': 'd14b9b9', 'uncommitted_changes': False, 'clock_limit_ghz': 5.76}. Established findings shown to the coder: no.

| Measure | Result |
|---|---|
| Correct verdict before review | 2/12 (17%) |
| Correct verdict after review | 2/12 (17%) |
| Most precise verdict (best) | 2/12 (17%) |
| Without any work: always SUPPORTED | 5/12 |
| Review turned wrong into right | 0 |
| Review turned right into wrong | 0 |
| Runs with a major review issue | 0 |
| Runs with errors | 0 |
| Mean coder / reviewer tokens | 4767.9 / 0.0 |
| Mean seconds per run | 38.3 |
| Wall-clock minutes (runs at once) | 2.3 (4) |
| Script timeouts / mean largest context | 0 / 16791.8 |

| Item | Expected | Verdicts (first -> final) | Correct |
|---|---|---|---|
| map_beats_kmeans | REJECTED | None | 0/1 |
| links_gain | SUPPORTED | None | 0/1 |
| robust_every_set | PARTLY_SUPPORTED | None | 0/1 |
| bigger_map | REJECTED | INCONCLUSIVE | 0/1 |
| short_training | SUPPORTED | None | 0/1 |
| limit_outliers | SUPPORTED | None | 0/1 |
| rqa_knows_nothing | REJECTED | None | 0/1 |
| vote_is_steadier | SUPPORTED | INCONCLUSIVE | 0/1 |
| crawling_easy | SUPPORTED | None | 0/1 |
| runs_mixed_up | REJECTED | None | 0/1 |
| untestable_adults | INCONCLUSIVE | INCONCLUSIVE | 1/1 |
| untestable_sensor | INCONCLUSIVE | INCONCLUSIVE | 1/1 |
