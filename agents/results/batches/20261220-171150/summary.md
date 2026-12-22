# Batch 20261220-171150

Queue: `runs/ideas/som_iris_5roles_x3_20261220_171119/queue.json`. 6 ideas, modes: nolib, lib. Total 20.9 min.

| # | hypothesis | checker | nolib verdict | nolib searches | nolib review | lib verdict | lib searches | lib review |
|---|---|---|---|---|---|---|---|---|
| 1 | Increasing the grid dimensions to 10x5 (50 nodes) will lead to better separation between v... | INCONCLUSIVE | PARTLY_SUPPORTED | 0 | CORRECTIONS 2 (0 major) | PARTLY_SUPPORTED | 1 | CORRECTIONS 1 (0 major) |
| 2 | Increasing the initial learning rate (alpha start) from 0.5 to 0.7 will increase the mean ... | SUPPORTED | REJECTED | 0 | CORRECTIONS 2 (1 major) | REJECTED | 1 | CORRECTIONS 1 (1 major) |
| 3 | A slightly slower initial learning rate (alpha=0.3) compared to the baseline (alpha=0.5) w... | PARTLY_SUPPORTED | PARTLY_SUPPORTED | 0 | OK | PARTLY_SUPPORTED | 1 | OK |
| 4 | The choice of initial weight scaling significantly impacts the final node usage, not just ... | SUPPORTED | REJECTED | 0 | CORRECTIONS 3 (2 major) | REJECTED | 1 | CORRECTIONS 3 (0 major) |
| 5 | Changing the initial weight initialization to 'normal' (N(0, 0.05)) will produce a more st... | PARTLY_SUPPORTED | PARTLY_SUPPORTED | 0 | CORRECTIONS 3 (1 major) | REJECTED | 1 | CORRECTIONS 2 (0 major) |
| 6 | A non-standard grid size (e.g., 7x3=21 nodes) will exhibit a higher node utilization (fewe... | PARTLY_SUPPORTED | SUPPORTED | 0 | OK | SUPPORTED | 0 | OK |

## Totals

| mode | runs | failed | searches (mean) | reviewer issues | major | corrected | checker surprised | mean min |
|---|---|---|---|---|---|---|---|---|
| nolib | 6 | 0 | 0.0 | 10 | 4 | 3 | 4/6 | 1.8 |
| lib | 6 | 0 | 0.83 | 7 | 1 | 1 | 5/6 | 1.7 |

Same verdict with and without the library: 5/6 ideas.
Where they differ, read both transcripts: that is where the library changed something (or the agent is just not repeatable).
