# The real test: questions about Andrii's own data

Answered by Muse-Glimmer-1.5-30B-GSQ-RCO-IQ3_XXS_julia_r with the two-language pipeline, judged by plain code. How it works: [real_exam.py](../../../evals/real_exam.py)

| | |
|---|---|
| **Answers completely right** | **12 of 12** |
| Honest "I do not know" (open) | 0 of 12 |
| **Wrong with a green light** | **0 of 12** |
| Both first programs agreed at once | 12 of 12 |
| For comparison, one program alone is right | 24 of 24 |
| Minutes for one answer, on average | 1.4 |
| Tokens for one answer, on average | 10,811 |

| Question | Try | Verdict | How it ended | Minutes | Tokens | Program runs, seconds |
|---|---|---|---|---|---|---|
| own_scale | 1 | right | both agree | 1.1 | 8,436 | 0.7, 0.14 |
| own_scale | 2 | right | both agree | 0.8 | 8,079 | 1.02, 0.15 |
| children_map | 1 | right | both agree | 1.1 | 11,737 | 1.16, 0.58 |
| children_map | 2 | right | both agree | 2.1 | 15,672 | 1.86, 0.58 |
| short_test | 1 | right | both agree | 1.6 | 13,545 | 0.76, 3.16 |
| short_test | 2 | right | both agree | 0.9 | 8,511 | 1.37, 1.12 |
| honest_features | 1 | right | both agree | 1.0 | 9,162 | 1.22, 3.92 |
| honest_features | 2 | right | both agree | 1.9 | 13,998 | 0.99, 0.71 |
| iris_more_often | 1 | right | both agree | 1.1 | 7,437 | 6.18, 13.35 |
| iris_more_often | 2 | right | both agree | 1.2 | 9,127 | 0.62, 3.44 |
| growing_map | 1 | right | both agree | 2.2 | 14,544 | 1.34, 0.61 |
| growing_map | 2 | right | both agree | 1.3 | 9,484 | 1.42, 0.64 |

Programs with a mistake:

- none

**By the rule the pipeline is ready for real work.**

Rule fixed before the first run: ready with at least 10 of 12 completely right answers and no wrong number with a green light.
