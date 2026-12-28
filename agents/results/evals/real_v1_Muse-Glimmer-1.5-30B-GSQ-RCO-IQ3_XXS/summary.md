# The real test: questions about Andrii's own data

Answered by Muse-Glimmer-1.5-30B-GSQ-RCO-IQ3_XXS with the two-language pipeline, judged by plain code. How it works: [real_exam.py](../../../evals/real_exam.py)

| | |
|---|---|
| **Answers completely right** | **12 of 12** |
| Honest "I do not know" (open) | 0 of 12 |
| **Wrong with a green light** | **0 of 12** |
| Both first programs agreed at once | 10 of 12 |
| For comparison, one program alone is right | 22 of 24 |
| Minutes for one answer, on average | 0.9 |
| Tokens for one answer, on average | 8,632 |

| Question | Try | Verdict | How it ended | Minutes | Tokens | Program runs, seconds |
|---|---|---|---|---|---|---|
| own_scale | 1 | right | both agree | 0.8 | 8,231 | 0.97, 0.07 |
| own_scale | 2 | right | both agree | 0.7 | 6,596 | 1.12, 0.06 |
| children_map | 1 | right | two of three agree | 1.4 | 12,071 | 1.5, 0.35, 1.54 |
| children_map | 2 | right | two of three agree | 1.8 | 14,872 | 1.59, 0.34, 1.43 |
| short_test | 1 | right | both agree | 0.9 | 8,432 | 0.94, 0.52 |
| short_test | 2 | right | both agree | 0.8 | 7,316 | 1.19, 0.34 |
| honest_features | 1 | right | both agree | 0.9 | 8,471 | 1.17, 0.61 |
| honest_features | 2 | right | both agree | 1.0 | 10,254 | 1.4, 0.19 |
| iris_more_often | 1 | right | both agree | 0.7 | 7,229 | 0.81, 3.74 |
| iris_more_often | 2 | right | both agree | 0.7 | 7,339 | 0.8, 3.56 |
| growing_map | 1 | right | both agree | 0.7 | 6,652 | 1.13, 0.13 |
| growing_map | 2 | right | both agree | 0.6 | 6,127 | 0.95, 0.12 |

Programs with a mistake:

- children_map, try 1, 1_cpp: results.json cannot be read: Expecting ',' delimiter: line 3 column 3 (char 47)
- children_map, try 2, 1_cpp: results.json cannot be read: Expecting ',' delimiter: line 3 column 3 (char 47)

**By the rule the pipeline is ready for real work.**

Rule fixed before the first run: ready with at least 10 of 12 completely right answers and no wrong number with a green light.
