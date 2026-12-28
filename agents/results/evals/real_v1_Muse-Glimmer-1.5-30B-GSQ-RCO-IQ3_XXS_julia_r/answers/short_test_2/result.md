# Both agree

Both languages give the same numbers.

| Result | 1_julia | 2_r |
|---|---|---|
| share_own | [0.5522486772486772, 0.787147266313933, 0.8912037037037037,  | [0.5522486772486772, 0.787147266313933, 0.8912037037037037,  |
| share_common | 0.9675925925925926 | 0.9675925925925926 |
| enough | 7 | 7 |
| right_with_3 | 7141 | 7141 |
| **Minutes of Muse** | 0.9 | 0.7 |
| **The program runs, seconds** | 1.37 | 1.12 |

- Decided by Muse, not by the task: Scaling is (x - mean) / standard deviation, using the sample standard deviation with denominator n - 1, except that a standard deviation of 0 gives a scaled value of 0.
- Decided by Muse, not by the task: For the own scale, each training child is scaled separately from its own 8 recordings, and each task prototype is the pooled mean of all scaled training recordings with that task.
- Decided by Muse, not by the task: For the common scale, all recordings are scaled with the fold training mean and standard deviation, and each task prototype is the pooled mean of all scaled training recordings with that task.
- Decided by Muse, not by the task: Child names are sorted in ascending lexicographic order, numbered from 0, and fold is number mod 9.
- Decided by Muse, not by the task: For each test child and each k, every unordered combination of k of its 8 recordings is used once, and each recording in the combination is classified using the scaling based only on that combination.
- Decided by Muse, not by the task: If no k in 2 to 8 satisfies the 'enough' condition for that k and all larger k, report 9.
- Decided by Muse, not by the task: The CSV file is parsed according to RFC 4180, including quoted field names containing commas or quotation marks.
- Example of Muse for share_own, is it what you mean? The first list entry is for k = 2 and the last entry is for k = 8, not for k = 1 or k = 9.
- Example of Muse for right_with_3, is it what you mean? This is a count, not a share: if 2 out of 4 classifications were correct, the share would be 0.5 but the corresponding count would be 2.

The program to use is in `1_julia/test/`. Start it with `bash run.sh`.
