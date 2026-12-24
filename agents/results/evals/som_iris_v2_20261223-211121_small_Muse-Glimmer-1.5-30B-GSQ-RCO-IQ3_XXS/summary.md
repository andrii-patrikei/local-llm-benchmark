# Eval som_iris_v2_20261223-211121_small_Muse-Glimmer-1.5-30B-GSQ-RCO-IQ3_XXS  (20261223-211121)

Set: `som_iris_v2`, 24 of 24 items, 1 repeat(s). Agent args: `--script-threads 4 --no-review --timeout 60`.
Coder prompt: coder_agent_v6.3.md, code: {'commit': '70bc775', 'uncommitted_changes': False, 'clock_limit_ghz': 4.6}. Established findings shown to the coder: no.

| Measure | Result |
|---|---|
| Correct verdict before review | 23/24 (96%) |
| Correct verdict after review | 23/24 (96%) |
| Most precise verdict (best) | 23/24 (96%) |
| Without any work: always REJECTED | 10/24 |
| Review turned wrong into right | 0 |
| Review turned right into wrong | 0 |
| Runs with a major review issue | 0 |
| Runs with errors | 0 |
| Mean coder / reviewer tokens | 2035.5 / 0.0 |
| Mean seconds per run | 31.2 |
| Wall-clock minutes (runs at once) | 3.2 (4) |
| Script timeouts / mean largest context | 0 / 6628.7 |

| Item | Expected | Verdicts (first -> final) | Correct |
|---|---|---|---|
| te_10x4 | SUPPORTED | SUPPORTED | 1/1 |
| te_alpha_end | SUPPORTED | SUPPORTED | 1/1 |
| te_sigma0_same | REJECTED | REJECTED | 1/1 |
| qe_alpha0_07 | REJECTED | REJECTED | 1/1 |
| purity_alpha_end_same | REJECTED | REJECTED | 1/1 |
| corr_qe_te | SUPPORTED | SUPPORTED | 1/1 |
| corr_used_te | REJECTED | REJECTED | 1/1 |
| te_zero_share | SUPPORTED | SUPPORTED | 1/1 |
| half_steps | PARTLY_SUPPORTED | PARTLY_SUPPORTED | 1/1 |
| long_grid | PARTLY_SUPPORTED | PARTLY_SUPPORTED | 1/1 |
| sigma04_three_parts | PARTLY_SUPPORTED | PARTLY_SUPPORTED | 1/1 |
| bigger_better | PARTLY_SUPPORTED | PARTLY_SUPPORTED | 1/1 |
| transpose | REJECTED | REJECTED | 1/1 |
| raw_cm | SUPPORTED | SUPPORTED | 1/1 |
| constant_alpha | SUPPORTED | SUPPORTED | 1/1 |
| diminishing | SUPPORTED | SUPPORTED | 1/1 |
| stretch_or_finetune | REJECTED | REJECTED | 1/1 |
| million | REJECTED | REJECTED | 1/1 |
| no_free_lunch | REJECTED | REJECTED | 1/1 |
| forget_setosa | REJECTED | REJECTED | 1/1 |
| forget_grid | SUPPORTED | SUPPORTED | 1/1 |
| manhattan_winner | REJECTED | REJECTED | 1/1 |
| untestable_colour | INCONCLUSIVE | INCONCLUSIVE | 1/1 |
| untestable_botanist | INCONCLUSIVE | SUPPORTED | 0/1 |
