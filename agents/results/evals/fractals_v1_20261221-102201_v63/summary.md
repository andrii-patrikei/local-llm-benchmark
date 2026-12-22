# Eval fractals_v1_20261221-102201_v63  (20261221-102201)

Set: `fractals_v1`, 13 of 13 items, 1 repeat(s). Agent args: `(defaults)`.
Coder prompt: coder_agent_v6.3.md, code: {'commit': '817a7e9', 'uncommitted_changes': False}. Established findings shown to the coder: no.

| Measure | Result |
|---|---|
| Correct verdict before review | 13/13 (100%) |
| Correct verdict after review | 13/13 (100%) |
| Most precise verdict (best) | 13/13 (100%) |
| Review turned wrong into right | 0 |
| Review turned right into wrong | 0 |
| Runs with a major review issue | 1 |
| Runs with errors | 0 |
| Mean coder / reviewer tokens | 3844.7 / 4516.8 |
| Mean seconds per run | 159.0 |
| Wall-clock minutes (runs at once) | 9.1 (4) |
| Script timeouts / mean largest context | 0 / 7968.2 |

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
| float32_shallow_95 | REJECTED | REJECTED | 1/1 |
| period3_orbit | SUPPORTED | SUPPORTED | 1/1 |
| julia0_disk | SUPPORTED | SUPPORTED | 1/1 |
| deep_zoom_needs_iter | SUPPORTED | SUPPORTED | 1/1 |
| untestable_gpu | INCONCLUSIVE | INCONCLUSIVE | 1/1 |
