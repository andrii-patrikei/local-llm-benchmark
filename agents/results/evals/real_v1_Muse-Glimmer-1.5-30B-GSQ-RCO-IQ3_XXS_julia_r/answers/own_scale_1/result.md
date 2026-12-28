# Both agree

Both languages give the same numbers.

| Result | 1_julia | 2_r |
|---|---|---|
| right_common | 418 | 418 |
| right_own | 429 | 429 |
| children_better | 9 | 9 |
| children_worse | 0 | 0 |
| mixed_up | [5, 6, 3] | [5, 6, 3] |
| **Minutes of Muse** | 1.1 | 0.5 |
| **The program runs, seconds** | 0.7 | 0.14 |

- Decided by Muse, not by the task: Child names are sorted lexicographically in ascending order before numbering from 0.
- Decided by Muse, not by the task: The own scale is applied to both training and test recordings, using the mean and sample standard deviation (n-1) of all 8 recordings of that same child.
- Decided by Muse, not by the task: mixed_up counts only incorrect predictions, with the actual and predicted tasks treated as an unordered pair, so both directions are combined.
- Example of Muse for mixed_up, is it what you mean? One actual task 1 predicted as 3 and one actual task 3 predicted as 1 together give [1, 3, 2].

The program to use is in `1_julia/test/`. Start it with `bash run.sh`.
