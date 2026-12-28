# Both agree

Both languages give the same numbers.

| Result | 1_cpp | 2_python |
|---|---|---|
| right_honest | 408 | 408 |
| right_convenient | 409 | 409 |
| features_all | [20, 22, 1, 5, 12] | [20, 22, 1, 5, 12] |
| features_fold_0 | [20, 22, 1, 5, 23] | [20, 22, 1, 5, 23] |
| always_chosen | 2 | 2 |
| **Minutes of Muse** | 0.9 | 0.8 |
| **The program runs, seconds** | 1.17 | 0.61 |

- Decided by Muse, not by the task: Child names are sorted lexicographically ascending by their string value and then numbered from 0.
- Decided by Muse, not by the task: Feature numbers are 0-based in the order of the feature columns in movement.csv, after child and task.
- Example of Muse for right_honest, is it what you mean? If 3 recordings are tested and 2 are correct, the value is 2 recordings, not 1 child or 2 tasks.
- Example of Muse for right_convenient, is it what you mean? If 3 recordings are tested and 2 are correct, the value is 2 recordings, not 1 child or 2 tasks.
- Example of Muse for features_all, is it what you mean? If features are chosen in order 5, then 2, then 9, the list is [5, 2, 9], not the sorted list [2, 5, 9].
- Example of Muse for features_fold_0, is it what you mean? If features are chosen in order 5, then 2, then 9, the list is [5, 2, 9], not the sorted list [2, 5, 9].
- Example of Muse for always_chosen, is it what you mean? If two fold sets are {0, 1, 2, 3, 4} and {0, 1, 5, 6, 7}, their intersection has size 2, so the count is 2.

The program to use is in `1_cpp/test/`. Start it with `bash run.sh`.
