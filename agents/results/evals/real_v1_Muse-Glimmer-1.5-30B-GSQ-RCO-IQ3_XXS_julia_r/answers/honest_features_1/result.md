# Both agree

Both languages give the same numbers.

| Result | 1_julia | 2_r |
|---|---|---|
| right_honest | 408 | 408 |
| right_convenient | 409 | 409 |
| features_all | [20, 22, 1, 5, 12] | [20, 22, 1, 5, 12] |
| features_fold_0 | [20, 22, 1, 5, 23] | [20, 22, 1, 5, 23] |
| always_chosen | 2 | 2 |
| **Minutes of Muse** | 0.9 | 1.0 |
| **The program runs, seconds** | 1.22 | 3.92 |

- Decided by Muse, not by the task: Child names are sorted lexicographically ascending as plain strings.
- Decided by Muse, not by the task: Scaling for a child uses all 8 recordings of that child, irrespective of the train/test split.
- Example of Muse for right_honest, is it what you mean? This counts individual recordings, not children; there are 432 recordings in total.
- Example of Muse for right_convenient, is it what you mean? This counts individual recordings, not children; there are 432 recordings in total.
- Example of Muse for features_all, is it what you mean? If features are selected in order 5, 2, 9, 1, 4, the result is [5, 2, 9, 1, 4], not the sorted list [1, 2, 4, 5, 9].
- Example of Muse for features_fold_0, is it what you mean? If features are selected in order 5, 2, 9, 1, 4, the result is [5, 2, 9, 1, 4], not the sorted list [1, 2, 4, 5, 9].
- Example of Muse for always_chosen, is it what you mean? If all nine fold sets contain features 3 and 7 and no other feature appears in all nine, the value is 2, counting distinct features, not occurrences.

The program to use is in `1_julia/test/`. Start it with `bash run.sh`.
