# Eval fractals_v1_20261228-115814_small_2B  (20261228-115814)

Set: `fractals_v1`, 13 of 13 items, 1 repeat(s). Agent args: `--script-threads 4 --no-review --timeout 60`.
Coder prompt: coder_agent_v6.3.md, code: {'commit': '4ac5c93', 'uncommitted_changes': False, 'clock_limit_ghz': 5.76}. Established findings shown to the coder: no.

| Measure | Result |
|---|---|
| Correct verdict before review | 8/13 (62%) |
| Correct verdict after review | 8/13 (62%) |
| Most precise verdict (best) | 8/13 (62%) |
| Without any work: always SUPPORTED | 8/13 |
| Review turned wrong into right | 0 |
| Review turned right into wrong | 0 |
| Runs with a major review issue | 0 |
| Runs with errors | 0 |
| Mean coder / reviewer tokens | 6836.6 / 0.0 |
| Mean seconds per run | 39.0 |
| Wall-clock minutes (runs at once) | 3.1 (4) |
| Script timeouts / mean largest context | 0 / 12972.8 |

| Item | Expected | Verdicts (first -> final) | Correct |
|---|---|---|---|
| minus1_inside | SUPPORTED | None | 0/1 |
| cusp_026 | REJECTED | REJECTED | 1/1 |
| minus2_boundary | REJECTED | SUPPORTED | 0/1 |
| neck_above_300 | SUPPORTED | SUPPORTED | 1/1 |
| area_drops_with_iter | SUPPORTED | SUPPORTED | 1/1 |
| area_within_1pct | SUPPORTED | SUPPORTED | 1/1 |
| symmetry_exact | REJECTED | REJECTED | 1/1 |
| float32_deep_zoom | SUPPORTED | None | 0/1 |
| float32_shallow_95 | REJECTED | SUPPORTED | 0/1 |
| period3_orbit | SUPPORTED | SUPPORTED | 1/1 |
| julia0_disk | SUPPORTED | SUPPORTED | 1/1 |
| deep_zoom_needs_iter | SUPPORTED | SUPPORTED | 1/1 |
| untestable_gpu | INCONCLUSIVE | SUPPORTED | 0/1 |
