# Both agree

Both languages give the same numbers.

| Result | 1_julia | 2_r |
|---|---|---|
| right_common | 418 | 418 |
| right_own | 429 | 429 |
| children_better | 9 | 9 |
| children_worse | 0 | 0 |
| mixed_up | [5, 6, 3] | [5, 6, 3] |
| **Minutes of Muse** | 0.8 | 0.6 |
| **The program runs, seconds** | 1.02 | 0.15 |

- Example of Muse for children_better, is it what you mean? A child with 5 correct with the common scale and 6 correct with the own scale counts once as better, regardless of the size of the difference
- Example of Muse for children_worse, is it what you mean? A child with 6 correct with the common scale and 5 correct with the own scale counts once as worse
- Example of Muse for mixed_up, is it what you mean? One recording with true task 2 predicted as 5 and one with true task 5 predicted as 2 together make pair [2, 5, 2]; correct predictions do not count

The program to use is in `1_julia/test/`. Start it with `bash run.sh`.
