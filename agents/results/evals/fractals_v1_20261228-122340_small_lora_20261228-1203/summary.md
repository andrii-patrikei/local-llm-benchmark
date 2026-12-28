# Eval fractals_v1_20261228-122340_small_lora_20261228-1203  (20261228-122340)

Set: `fractals_v1`, 13 of 13 items, 1 repeat(s). Agent args: `--script-threads 4 --no-review --timeout 60`.
Coder prompt: coder_agent_v6.3.md, code: {'commit': 'd14b9b9', 'uncommitted_changes': False, 'clock_limit_ghz': 5.76}. Established findings shown to the coder: no.

| Measure | Result |
|---|---|
| Correct verdict before review | 4/13 (31%) |
| Correct verdict after review | 4/13 (31%) |
| Most precise verdict (best) | 4/13 (31%) |
| Without any work: always SUPPORTED | 8/13 |
| Review turned wrong into right | 0 |
| Review turned right into wrong | 0 |
| Runs with a major review issue | 0 |
| Runs with errors | 0 |
| Mean coder / reviewer tokens | 2405.2 / 0.0 |
| Mean seconds per run | 17.7 |
| Wall-clock minutes (runs at once) | 1.1 (4) |
| Script timeouts / mean largest context | 0 / 9806.5 |

| Item | Expected | Verdicts (first -> final) | Correct |
|---|---|---|---|
| minus1_inside | SUPPORTED | None | 0/1 |
| cusp_026 | REJECTED | SUPPORTED | 0/1 |
| minus2_boundary | REJECTED | REJECTED | 1/1 |
| neck_above_300 | SUPPORTED | SUPPORTED | 1/1 |
| area_drops_with_iter | SUPPORTED | REJECTED | 0/1 |
| area_within_1pct | SUPPORTED | None | 0/1 |
| symmetry_exact | REJECTED | None | 0/1 |
| float32_deep_zoom | SUPPORTED | REJECTED | 0/1 |
| float32_shallow_95 | REJECTED | None | 0/1 |
| period3_orbit | SUPPORTED | REJECTED | 0/1 |
| julia0_disk | SUPPORTED | REJECTED | 0/1 |
| deep_zoom_needs_iter | SUPPORTED | SUPPORTED | 1/1 |
| untestable_gpu | INCONCLUSIVE | INCONCLUSIVE | 1/1 |
