# Eval movement_v1_20261223-211436_small_Muse-Glimmer-1.5-30B-GSQ-RCO-IQ3_XXS  (20261223-211436)

Set: `movement_v1`, 12 of 12 items, 1 repeat(s). Agent args: `--script-threads 4 --no-review --timeout 120`.
Coder prompt: coder_agent_v6.3.md, code: {'commit': '70bc775', 'uncommitted_changes': False, 'clock_limit_ghz': 4.6}. Established findings shown to the coder: no.

| Measure | Result |
|---|---|
| Correct verdict before review | 11/12 (92%) |
| Correct verdict after review | 11/12 (92%) |
| Most precise verdict (best) | 11/12 (92%) |
| Without any work: always SUPPORTED | 5/12 |
| Review turned wrong into right | 0 |
| Review turned right into wrong | 0 |
| Runs with a major review issue | 0 |
| Runs with errors | 0 |
| Mean coder / reviewer tokens | 1712.0 / 0.0 |
| Mean seconds per run | 44.6 |
| Wall-clock minutes (runs at once) | 2.4 (4) |
| Script timeouts / mean largest context | 0 / 9512.2 |

| Item | Expected | Verdicts (first -> final) | Correct |
|---|---|---|---|
| map_beats_kmeans | REJECTED | REJECTED | 1/1 |
| links_gain | SUPPORTED | SUPPORTED | 1/1 |
| robust_every_set | PARTLY_SUPPORTED | PARTLY_SUPPORTED | 1/1 |
| bigger_map | REJECTED | REJECTED | 1/1 |
| short_training | SUPPORTED | SUPPORTED | 1/1 |
| limit_outliers | SUPPORTED | SUPPORTED | 1/1 |
| rqa_knows_nothing | REJECTED | REJECTED | 1/1 |
| vote_is_steadier | SUPPORTED | SUPPORTED | 1/1 |
| crawling_easy | SUPPORTED | PARTLY_SUPPORTED | 0/1 |
| runs_mixed_up | REJECTED | REJECTED | 1/1 |
| untestable_adults | INCONCLUSIVE | INCONCLUSIVE | 1/1 |
| untestable_sensor | INCONCLUSIVE | INCONCLUSIVE | 1/1 |
