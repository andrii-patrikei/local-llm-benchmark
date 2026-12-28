# Both agree

Both languages give the same numbers.

| Result | 1_cpp | 2_python |
|---|---|---|
| right_common | 418 | 418 |
| right_own | 429 | 429 |
| children_better | 9 | 9 |
| children_worse | 0 | 0 |
| mixed_up | [5, 6, 3] | [5, 6, 3] |
| **Minutes of Muse** | 0.7 | 0.4 |
| **The program runs, seconds** | 1.12 | 0.06 |

- Decided by Muse, not by the task: mixed_up counts only incorrect predictions, using the unordered pair of true and predicted tasks, with both directions summed
- Decided by Muse, not by the task: own scaling is applied to each child separately, using that child's 8 recordings, for both training and test recordings
- Example of Muse for mixed_up, is it what you mean? If one recording has true task 1 predicted as 3 and another has true task 3 predicted as 1, they contribute 2 to pair [1, 3]; correct predictions are not counted.

The program to use is in `1_cpp/test/`. Start it with `bash run.sh`.
