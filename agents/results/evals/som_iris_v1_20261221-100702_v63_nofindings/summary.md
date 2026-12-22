# Eval som_iris_v1_20261221-100702_v63_nofindings  (20261221-100702)

Set: `som_iris_v1`, 13 of 13 items, 1 repeat(s). Agent args: `(defaults)`.
Coder prompt: coder_agent_v6.3.md, code: {'commit': '817a7e9', 'uncommitted_changes': False}. Established findings shown to the coder: no.

| Measure | Result |
|---|---|
| Correct verdict before review | 13/13 (100%) |
| Correct verdict after review | 13/13 (100%) |
| Most precise verdict (best) | 12/13 (92%) |
| Review turned wrong into right | 0 |
| Review turned right into wrong | 0 |
| Runs with a major review issue | 2 |
| Runs with errors | 0 |
| Mean coder / reviewer tokens | 3633.8 / 3924.2 |
| Mean seconds per run | 136.5 |
| Wall-clock minutes (runs at once) | 9.4 (4) |
| Script timeouts / mean largest context | 0 / 8731.9 |

| Item | Expected | Verdicts (first -> final) | Correct |
|---|---|---|---|
| init_uniform | REJECTED | REJECTED | 1/1 |
| init_pca_same | SUPPORTED | SUPPORTED | 1/1 |
| grid44_purity | REJECTED | REJECTED | 1/1 |
| steps_20k | SUPPORTED | SUPPORTED | 1/1 |
| te_20k_above_01 | REJECTED | REJECTED | 1/1 |
| sigma_end_tradeoff | SUPPORTED | PARTLY_SUPPORTED | 1/1 |
| alpha_01 | SUPPORTED | SUPPORTED | 1/1 |
| grid1010_used | REJECTED | REJECTED | 1/1 |
| te_most_seeds | REJECTED | REJECTED | 1/1 |
| setosa_connected | SUPPORTED | SUPPORTED | 1/1 |
| setosa_never_mixed | REJECTED | REJECTED | 1/1 |
| setosa_corner | PARTLY_SUPPORTED | PARTLY_SUPPORTED | 1/1 |
| untestable_season | INCONCLUSIVE | INCONCLUSIVE | 1/1 |
