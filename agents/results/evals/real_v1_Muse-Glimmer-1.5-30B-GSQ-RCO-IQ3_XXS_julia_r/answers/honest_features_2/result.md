# Both agree

Both languages give the same numbers.

| Result | 1_julia | 2_r |
|---|---|---|
| right_honest | 408 | 408 |
| right_convenient | 409 | 409 |
| features_all | [20, 22, 1, 5, 12] | [20, 22, 1, 5, 12] |
| features_fold_0 | [20, 22, 1, 5, 23] | [20, 22, 1, 5, 23] |
| always_chosen | 2 | 2 |
| **Minutes of Muse** | 1.1 | 1.9 |
| **The program runs, seconds** | 0.99 | 0.71 |

- Decided by Muse, not by the task: Child names are sorted lexicographically in ascending order, and numbering restarts for each subgroup used in feature selection.
- Decided by Muse, not by the task: Scaling for a child uses all 8 of that child's recordings, even when the child is in the test fold.
- Decided by Muse, not by the task: Feature numbers are the file order, 0 to 26; ties when choosing a feature use the smaller feature number, and prediction ties use the smaller task number.
- Example of Muse for features_all, is it what you mean? If features are picked 10 then 3, the list is [10, 3], not the sorted list [3, 10].
- Example of Muse for always_chosen, is it what you mean? If two fold sets are {0, 1, 2, 3, 4} and {0, 1, 2, 5, 6}, the shared features are 0, 1 and 2, so the count is 3, not 5.

The program to use is in `1_julia/test/`. Start it with `bash run.sh`.
