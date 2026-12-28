# Both agree

Both languages give the same numbers.

| Result | 1_julia | 2_r |
|---|---|---|
| share_own | [0.5522486772486772, 0.787147266313933, 0.8912037037037037,  | [0.5522486772486772, 0.787147266313933, 0.8912037037037037,  |
| share_common | 0.9675925925925926 | 0.9675925925925926 |
| enough | 7 | 7 |
| right_with_3 | 7141 | 7141 |
| **Minutes of Muse** | 0.9 | 1.6 |
| **The program runs, seconds** | 0.76 | 3.16 |

- Decided by Muse, not by the task: Child names are sorted lexicographically as strings, then numbered from 0; fold is child_number mod 9.
- Decided by Muse, not by the task: Task prototypes are the pooled mean over all scaled training recordings with that task, not a mean of per-child means.
- Decided by Muse, not by the task: For the common scale, each fold's training recordings are scaled with the training mean and sample standard deviation (denominator 383), prototypes are computed from those scaled training recordings, and each test child's 8 recordings are scaled with the same training mean and standard deviation.
- Decided by Muse, not by the task: A standard deviation of 0 gives scaled value 0 for both training and test recordings.
- Decided by Muse, not by the task: Ties in Euclidean distance are resolved by choosing the smaller task number.
- Decided by Muse, not by the task: 'enough' requires share_own[k] > share_common strictly for k and for every larger k up to 8.
- Example of Muse for share_common, is it what you mean? There are 432 recordings in total, one per line. If 200 are classified correctly, share_common is 200/432, not a count.
- Example of Muse for enough, is it what you mean? If share_common is 0.50 and share_own for k=2..8 is 0.60, 0.40, 0.60, 0.60, 0.60, 0.60, 0.60, then enough is 3, not 2, because k=2 is followed by a k that is not better.
- Example of Muse for right_with_3, is it what you mean? For one child there are C(8,3)=56 choices, each with 3 recordings, so 54*56*3=9072 total answers. right_with_3 is the number correct among those 9072 answers, not the share.

The program to use is in `1_julia/test/`. Start it with `bash run.sh`.
