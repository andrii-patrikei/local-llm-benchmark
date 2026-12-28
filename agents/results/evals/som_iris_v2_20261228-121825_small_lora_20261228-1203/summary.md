# Eval som_iris_v2_20261228-121825_small_lora_20261228-1203  (20261228-121825)

Set: `som_iris_v2`, 24 of 24 items, 1 repeat(s). Agent args: `--script-threads 4 --no-review --timeout 60`.
Coder prompt: coder_agent_v6.3.md, code: {'commit': 'd14b9b9', 'uncommitted_changes': False, 'clock_limit_ghz': 5.76}. Established findings shown to the coder: no.

| Measure | Result |
|---|---|
| Correct verdict before review | 11/24 (46%) |
| Correct verdict after review | 11/24 (46%) |
| Most precise verdict (best) | 11/24 (46%) |
| Without any work: always REJECTED | 10/24 |
| Review turned wrong into right | 0 |
| Review turned right into wrong | 0 |
| Runs with a major review issue | 0 |
| Runs with errors | 0 |
| Mean coder / reviewer tokens | 3183.0 / 0.0 |
| Mean seconds per run | 25.2 |
| Wall-clock minutes (runs at once) | 2.9 (4) |
| Script timeouts / mean largest context | 0 / 11273.5 |

| Item | Expected | Verdicts (first -> final) | Correct |
|---|---|---|---|
| te_10x4 | SUPPORTED | REJECTED | 0/1 |
| te_alpha_end | SUPPORTED | SUPPORTED | 1/1 |
| te_sigma0_same | REJECTED | INCONCLUSIVE | 0/1 |
| qe_alpha0_07 | REJECTED | REJECTED | 1/1 |
| purity_alpha_end_same | REJECTED | REJECTED | 1/1 |
| corr_qe_te | SUPPORTED | SUPPORTED | 1/1 |
| corr_used_te | REJECTED | REJECTED | 1/1 |
| te_zero_share | SUPPORTED | SUPPORTED | 1/1 |
| half_steps | PARTLY_SUPPORTED | PARTLY_SUPPORTED | 1/1 |
| long_grid | PARTLY_SUPPORTED | REJECTED | 0/1 |
| sigma04_three_parts | PARTLY_SUPPORTED | SUPPORTED | 0/1 |
| bigger_better | PARTLY_SUPPORTED | SUPPORTED | 0/1 |
| transpose | REJECTED | REJECTED | 1/1 |
| raw_cm | SUPPORTED | REJECTED | 0/1 |
| constant_alpha | SUPPORTED | SUPPORTED | 1/1 |
| diminishing | SUPPORTED | None | 0/1 |
| stretch_or_finetune | REJECTED | None | 0/1 |
| million | REJECTED | REJECTED | 1/1 |
| no_free_lunch | REJECTED | REJECTED | 1/1 |
| forget_setosa | REJECTED | None | 0/1 |
| forget_grid | SUPPORTED | None | 0/1 |
| manhattan_winner | REJECTED | None | 0/1 |
| untestable_colour | INCONCLUSIVE | None | 0/1 |
| untestable_botanist | INCONCLUSIVE | None | 0/1 |
