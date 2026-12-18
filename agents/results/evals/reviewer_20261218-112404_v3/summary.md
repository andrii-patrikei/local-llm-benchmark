# Reviewer eval reviewer_20261218-112404_v3

Prompt: `reviewer_v3.md`, 8 cases, 1 repeat(s).

| Measure | Result |
|---|---|
| Planted mistakes caught (major issue) | 8/8 |
| ... and the issue names the mistake | 8/8 |
| False alarms on clean verdicts | 0/8 |
| Mean tokens / seconds per review | 780 / 4.9 |

| Case | Planted mistake | Caught | Clean: false alarm |
|---|---|---|---|
| all_vs_most | SUPPORTED for an 'every seed' claim that fails in seed 4 | 1/1 | 0/1 |
| buggy_early_script | relies on step01, whose zip(b, y, sp) loop stops after 3 samples; step02 shows 5 mixed nodes | 1/1 | 0/1 |
| manhattan_called_chebyshev | the code computes Manhattan distance (abs + abs) but the verdict calls it Chebyshev | 1/1 | 0/1 |
| min_as_mean | the minimum TE reported as the mean, which flips the verdict | 1/1 | 0/1 |
| rows_cols_swapped | rows and columns swapped (nodes 30-39 are rows 6-7, all columns) | 1/1 | 0/1 |
| seed_count | claims 10 seeds, only seeds 0-4 were run | 1/1 | 0/1 |
| total_vs_per_seed | a total over 10 seeds reported as the value per seed | 1/1 | 0/1 |
| untested_because | an explanation ('because the unused nodes keep their starting values') that no script tested | 1/1 | 0/1 |
