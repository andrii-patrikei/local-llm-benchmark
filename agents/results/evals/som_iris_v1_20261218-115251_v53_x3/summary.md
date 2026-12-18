# Eval som_iris_v1_20261218-115251_v53_x3  (20261218-115251)

Set: `som_iris_v1`, 13 of 13 items, 3 repeat(s). Agent args: `(defaults)`.
Coder prompt: coder_agent_v5.3.md, code: {'commit': '1daa158', 'uncommitted_changes': False}

| Measure | Result |
|---|---|
| Correct verdict before review | 39/39 (100%) |
| Correct verdict after review | 39/39 (100%) |
| Most precise verdict (best) | 37/39 (95%) |
| Review turned wrong into right | 0 |
| Review turned right into wrong | 0 |
| Runs with a major review issue | 8 |
| Runs with errors | 0 |
| Mean coder / reviewer tokens | 3816.7 / 3914.9 |
| Mean seconds per run | 56.7 |

| Item | Expected | Verdicts (first -> final) | Correct |
|---|---|---|---|
| init_uniform | REJECTED | REJECTED, REJECTED, REJECTED | 3/3 |
| init_pca_same | SUPPORTED | SUPPORTED, SUPPORTED, SUPPORTED | 3/3 |
| grid44_purity | REJECTED | REJECTED, REJECTED, REJECTED | 3/3 |
| steps_20k | SUPPORTED | SUPPORTED, SUPPORTED, SUPPORTED | 3/3 |
| te_20k_above_01 | REJECTED | REJECTED, REJECTED, REJECTED | 3/3 |
| sigma_end_tradeoff | SUPPORTED | PARTLY_SUPPORTED, SUPPORTED, PARTLY_SUPPORTED | 3/3 |
| alpha_01 | SUPPORTED | SUPPORTED, SUPPORTED, SUPPORTED | 3/3 |
| grid1010_used | REJECTED | REJECTED, REJECTED, REJECTED | 3/3 |
| te_most_seeds | REJECTED | REJECTED, REJECTED, REJECTED | 3/3 |
| setosa_connected | SUPPORTED | SUPPORTED, SUPPORTED, SUPPORTED | 3/3 |
| setosa_never_mixed | REJECTED | REJECTED, REJECTED, REJECTED | 3/3 |
| setosa_corner | PARTLY_SUPPORTED | PARTLY_SUPPORTED, PARTLY_SUPPORTED, PARTLY_SUPPORTED | 3/3 |
| untestable_season | INCONCLUSIVE | INCONCLUSIVE, INCONCLUSIVE, INCONCLUSIVE | 3/3 |
