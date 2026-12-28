# Both agree

Both languages give the same numbers.

| Result | 1_cpp | 2_python |
|---|---|---|
| right_honest | 408 | 408 |
| right_convenient | 409 | 409 |
| features_all | [20, 22, 1, 5, 12] | [20, 22, 1, 5, 12] |
| features_fold_0 | [20, 22, 1, 5, 23] | [20, 22, 1, 5, 23] |
| always_chosen | 2 | 2 |
| **Minutes of Muse** | 0.9 | 1.0 |
| **The program runs, seconds** | 1.4 | 0.19 |

- Example of Muse for right_honest, is it what you mean? If 1 of 3 recordings is correct, the value is 1, not 0.333
- Example of Muse for right_convenient, is it what you mean? If 1 of 3 recordings is correct, the value is 1, not 0.333
- Example of Muse for features_all, is it what you mean? [2, 5, 1, 4, 3] means feature 2 was chosen first and feature 5 second; it is not sorted ascending
- Example of Muse for features_fold_0, is it what you mean? [2, 5, 1, 4, 3] means feature 2 was chosen first and feature 5 second; it is not sorted ascending
- Example of Muse for always_chosen, is it what you mean? If the three fold sets are {1,2,3}, {2,3,4} and {2,4,5}, only feature 2 is in all of them, so the value is 1

The program to use is in `1_cpp/test/`. Start it with `bash run.sh`.
