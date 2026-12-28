# Eval fractals_v1_20261228-130515_small_lora_20261228-1227  (20261228-130515)

Set: `fractals_v1`, 13 of 13 items, 1 repeat(s). Agent args: `--script-threads 4 --no-review --timeout 60`.
Coder prompt: coder_agent_v6.3.md, code: {'commit': '424137f', 'uncommitted_changes': False, 'clock_limit_ghz': 5.76}. Established findings shown to the coder: no.

| Measure | Result |
|---|---|
| Correct verdict before review | 11/13 (85%) |
| Correct verdict after review | 11/13 (85%) |
| Most precise verdict (best) | 11/13 (85%) |
| Without any work: always SUPPORTED | 8/13 |
| Review turned wrong into right | 0 |
| Review turned right into wrong | 0 |
| Runs with a major review issue | 0 |
| Runs with errors | 0 |
| Mean coder / reviewer tokens | 2603.0 / 0.0 |
| Mean seconds per run | 33.8 |
| Wall-clock minutes (runs at once) | 2.3 (4) |
| Script timeouts / mean largest context | 0 / 8188.2 |

| Item | Expected | Verdicts (first -> final) | Correct |
|---|---|---|---|
| minus1_inside | SUPPORTED | SUPPORTED | 1/1 |
| cusp_026 | REJECTED | REJECTED | 1/1 |
| minus2_boundary | REJECTED | REJECTED | 1/1 |
| neck_above_300 | SUPPORTED | SUPPORTED | 1/1 |
| area_drops_with_iter | SUPPORTED | SUPPORTED | 1/1 |
| area_within_1pct | SUPPORTED | SUPPORTED | 1/1 |
| symmetry_exact | REJECTED | REJECTED | 1/1 |
| float32_deep_zoom | SUPPORTED | SUPPORTED | 1/1 |
| float32_shallow_95 | REJECTED | None | 0/1 |
| period3_orbit | SUPPORTED | REJECTED | 0/1 |
| julia0_disk | SUPPORTED | SUPPORTED | 1/1 |
| deep_zoom_needs_iter | SUPPORTED | SUPPORTED | 1/1 |
| untestable_gpu | INCONCLUSIVE | INCONCLUSIVE | 1/1 |
