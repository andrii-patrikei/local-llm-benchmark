# Every look at the 27 locked children

27 of the 81 children were set aside on Dec 21, 2026, before anything was tried: the first 27 names in the
order of sha256("locked-v1:" + name). Nothing is chosen on them. Each look makes the next one a little less
honest, so every one is written down here.

## Look 1: Dec 21, experiments/movement_reading.py

Six methods, fixed in advance. Reading the groups from the links: +4.2 points. Ten small maps that vote: +6.5.
[Report](../experiments/movement_reading/report.md)

## Look 2: Dec 22, step 10 after the first night (features compared over all children)

| Method | rqa | autocorr | spectr | mix | tsfresh | Mean |
|---|---|---|---|---|---|---|
| robust_map | 0.377 | 0.794 | 0.972 | 0.942 | 0.926 | 0.802 |
| vote_links | 0.589 | 0.839 | 0.984 | 0.960 | 0.968 | 0.868 |
| best of the night (idea 504) | 0.648 | 0.851 | 0.960 | 0.957 | 0.977 | 0.879 |

best of the night against vote_links: +1.0 points (standard error 0.6), children better / worse 19 / 8

## Look 3: Dec 22, experiments/child_zscore.py

Six methods with both scales, fixed in advance. Every child compared with itself: published map +19.4 points
(27 of 27 children better), vote_links +7.7 (26 of 27). [Report](../experiments/child_zscore/report.md)

## Look 4: 2026-12-22 07:13, step 10, task movement_own, commit ba5aa8d

| Method | rqa | autocorr | spectr | mix | tsfresh | Mean |
|---|---|---|---|---|---|---|
| published map, as in the article | 0.370 | 0.654 | 0.795 | 0.893 | 0.905 | 0.723 |
| robust_map | 0.664 | 0.926 | 0.997 | 0.975 | 0.984 | 0.909 |
| vote_links | 0.777 | 0.969 | 0.998 | 0.995 | 1.000 | 0.948 |
| best.py | 0.785 | 0.963 | 1.000 | 0.991 | 0.995 | 0.947 |

best.py against published map, as in the article: +22.4 points (standard error 0.9), children better / worse 27 / 0

best.py against robust_map: +3.8 points (standard error 0.5), children better / worse 24 / 2

best.py against vote_links: -0.1 points (standard error 0.5), children better / worse 13 / 10

This look only tested the program, before the first night on this task. The method that is called best.py here was
not kept, and nothing was chosen from it. Five guesses at what it was did not match (the program showed only "same"
or "different"). From now on every look saves its method in locked_looks/.

## Look 5: Dec 22, experiments/whitening.py

Five methods, fixed in advance, every child on its own scale. Main comparison: ten short maps with whitening (idea 374
of the third block) against the same without. The best program of the loop is the last one that it kept (idea 380).

| Method | rqa | autocorr | spectr | mix | tsfresh | Mean |
|---|---|---|---|---|---|---|
| published map | 0.710 | 0.919 | 0.994 | 0.986 | 0.968 | 0.916 |
| vote_links | 0.771 | 0.969 | 0.998 | 0.996 | 1.000 | 0.947 |
| vote_links, whitened | 0.857 | 0.949 | 0.984 | 0.985 | 1.000 | 0.955 |
| best program of the loop | 0.876 | 0.956 | 0.986 | 0.990 | 1.000 | 0.962 |
| with labels: LDA | 0.917 | 0.968 | 0.995 | 0.995 | 0.995 | 0.974 |

Whitening: +0.8 points (95% interval +0.1 to +1.6, p = 0.048), children better / worse 19 / 7. Half of what the 54
children had shown (+1.6), and all of it in rqa. The best program of the loop against vote_links: +1.5 points
(+0.6 to +2.4, p = 0.003), 21 / 6. [Report](../experiments/whitening/report.md)

## Look 6: Dec 22, evening, experiments/cloud_ideas (Haiku, Sonnet and Opus in the place of Qwen)

Three programs, fixed in advance: the start of the third block, the last program of Opus after 8 ideas, the last program of the
local loop (the same as in look 5). Haiku and Sonnet kept nothing, so their program is the start.

| Method | rqa | autocorr | spectr | mix | tsfresh | Mean |
|---|---|---|---|---|---|---|
| start (idea 8, twenty maps that vote) | 0.789 | 0.967 | 0.998 | 0.995 | 1.000 | 0.950 |
| local loop, idea 380 | 0.873 | 0.955 | 0.987 | 0.991 | 1.000 | 0.961 |
| Opus, idea 109 | 0.925 | 0.968 | 0.995 | 0.991 | 0.995 | 0.975 |

Opus against the start: +2.5 points (95% interval +1.3 to +3.7), children better / worse 20 / 5.
Opus against the local loop: +1.4 points (+0.3 to +2.4). [Report](../experiments/cloud_ideas/report.md),
[the program](../experiments/cloud_ideas/programs/)

## Look 7: 2026-12-28 10:15, experiments/locked_pairs_map

The pairs map on raw signals, learned from the 54 children, each of the 216 recordings placed alone. Methods and rule fixed in
advance ([the program](../experiments/locked_pairs_map/run.py)).

| Method | By node | By group |
|---|---|---|
| usual map | 182 of 216 (84.3%) | 130 of 216 (60.2%) |
| simple trick | 191 of 216 (88.4%) | 168 of 216 (77.8%) |
| trick and walks | 191 of 216 (88.4%) | 168 of 216 (77.8%) |
| pairs map | 208 of 216 (96.3%) | 207 of 216 (95.8%) |
| with labels | 212 of 216 (98.1%) | 212 of 216 (98.1%) |

Pairs map against usual map, by group: 27 children better, 0 worse, p = 1.5e-08
Pairs map against simple trick, by group: 25 children better, 0 worse, p = 6e-08
Pairs map against trick and walks, by group: 25 children better, 0 worse, p = 6e-08

By the rule: **confirmed**
