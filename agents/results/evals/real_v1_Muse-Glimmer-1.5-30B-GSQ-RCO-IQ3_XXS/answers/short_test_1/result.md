# Both agree

Both languages give the same numbers.

| Result | 1_cpp | 2_python |
|---|---|---|
| share_own | [0.5522486772486772, 0.787147266313933, 0.8912037037037037,  | [0.5522486772486772, 0.787147266313933, 0.8912037037037037,  |
| share_common | 0.9675925925925926 | 0.9675925925925926 |
| enough | 7 | 7 |
| right_with_3 | 7141 | 7141 |
| **Minutes of Muse** | 0.9 | 0.7 |
| **The program runs, seconds** | 0.94 | 0.52 |

- Example of Muse for share_own, is it what you mean? If there are 2 correct answers out of 4 predictions, the share is 0.5, not 2.
- Example of Muse for share_common, is it what you mean? If 216 of 432 recordings are correct, the share is 0.5, not 216.
- Example of Muse for right_with_3, is it what you mean? One child has C(8, 3) = 56 subsets of 3 recordings, each subset gives 3 predictions, so one child contributes 168 predictions in total.

The program to use is in `1_cpp/test/`. Start it with `bash run.sh`.
