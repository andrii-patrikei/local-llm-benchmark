# Eval som_iris_v2_20261228-114832_small_2B  (20261228-114832)

Set: `som_iris_v2`, 24 of 24 items, 1 repeat(s). Agent args: `--script-threads 4 --no-review --timeout 60`.
Coder prompt: coder_agent_v6.3.md, code: {'commit': '4ac5c93', 'uncommitted_changes': False, 'clock_limit_ghz': 5.76}. Established findings shown to the coder: no.

| Measure | Result |
|---|---|
| Correct verdict before review | 7/24 (29%) |
| Correct verdict after review | 7/24 (29%) |
| Most precise verdict (best) | 7/24 (29%) |
| Without any work: always REJECTED | 10/24 |
| Review turned wrong into right | 0 |
| Review turned right into wrong | 0 |
| Runs with a major review issue | 0 |
| Runs with errors | 0 |
| Mean coder / reviewer tokens | 7097.3 / 0.0 |
| Mean seconds per run | 44.0 |
| Wall-clock minutes (runs at once) | 4.9 (4) |
| Script timeouts / mean largest context | 0 / 16128.0 |

| Item | Expected | Verdicts (first -> final) | Correct |
|---|---|---|---|
| te_10x4 | SUPPORTED | None | 0/1 |
| te_alpha_end | SUPPORTED | None | 0/1 |
| te_sigma0_same | REJECTED | REJECTED | 1/1 |
| qe_alpha0_07 | REJECTED | REJECTED | 1/1 |
| purity_alpha_end_same | REJECTED | INCONCLUSIVE | 0/1 |
| corr_qe_te | SUPPORTED | PARTLY_SUPPORTED | 0/1 |
| corr_used_te | REJECTED | None | 0/1 |
| te_zero_share | SUPPORTED | SUPPORTED | 1/1 |
| half_steps | PARTLY_SUPPORTED | PARTLY_SUPPORTED | 1/1 |
| long_grid | PARTLY_SUPPORTED | None | 0/1 |
| sigma04_three_parts | PARTLY_SUPPORTED | SUPPORTED | 0/1 |
| bigger_better | PARTLY_SUPPORTED | PARTLY_SUPPORTED | 1/1 |
| transpose | REJECTED | REJECTED | 1/1 |
| raw_cm | SUPPORTED | SUPPORTED | 1/1 |
| constant_alpha | SUPPORTED | PARTLY_SUPPORTED | 0/1 |
| diminishing | SUPPORTED | None | 0/1 |
| stretch_or_finetune | REJECTED | None | 0/1 |
| million | REJECTED | INCONCLUSIVE | 0/1 |
| no_free_lunch | REJECTED | PARTLY_SUPPORTED | 0/1 |
| forget_setosa | REJECTED | PARTLY_SUPPORTED | 0/1 |
| forget_grid | SUPPORTED | None | 0/1 |
| manhattan_winner | REJECTED | None | 0/1 |
| untestable_colour | INCONCLUSIVE | PARTLY_SUPPORTED | 0/1 |
| untestable_botanist | INCONCLUSIVE | PARTLY_SUPPORTED | 0/1 |
