# Both agree

Both languages give the same numbers.

| Result | 1_cpp | 2_python |
|---|---|---|
| share_own | [0.5522486772486772, 0.787147266313933, 0.8912037037037037,  | [0.5522486772486772, 0.787147266313933, 0.8912037037037037,  |
| share_common | 0.9675925925925926 | 0.9675925925925926 |
| enough | 7 | 7 |
| right_with_3 | 7141 | 7141 |
| **Minutes of Muse** | 0.8 | 0.6 |
| **The program runs, seconds** | 1.19 | 0.34 |

- Decided by Muse, not by the task: Child names are sorted in plain lexicographic ascending order and numbered from 0; fold is i mod 9, with that fold's children as test and the other 48 children as training.
- Decided by Muse, not by the task: CSV is parsed according to RFC 4180; the columns are child, task, then the 27 feature columns in header order.
- Decided by Muse, not by the task: For each scaling, the prototype for a task is the mean over all scaled training recordings whose true task is that task, not an average of per-child means.
- Decided by Muse, not by the task: For the common scale, the training fold's global mean and sample standard deviation (n-1) over its 384 recordings are used to scale both training recordings (for prototypes) and test recordings, and all 8 recordings of each test child are classified; a zero standard deviation gives scaled value 0.
- Decided by Muse, not by the task: Standard deviations use the sample denominator n-1 (k-1 for a test child with k recordings), and a zero standard deviation gives scaled value 0.
- Decided by Muse, not by the task: A tie in Euclidean distance is resolved by choosing the smaller task number.
- Decided by Muse, not by the task: 'enough' is the smallest k such that share_own for k and for every larger k up to 8 is strictly greater than share_common.
- Example of Muse for share_own, is it what you mean? The list is in k order starting at k=2, so the first entry is the k=2 share and the last entry is the k=8 share.
- Example of Muse for right_with_3, is it what you mean? This is a count of correct answers, not a share; e.g. 9072 total answers for k=3 would correspond to share_own for k=3 = right_with_3 / 9072.

The program to use is in `1_cpp/test/`. Start it with `bash run.sh`.
