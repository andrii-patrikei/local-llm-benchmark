# Both agree

Both languages give the same numbers.

| Result | 1_julia | 2_r |
|---|---|---|
| quantization_error | 2.341070605796949 | 2.34107060579695 |
| topographic_error | 0.006944444444444444 | 0.00694444444444444 |
| empty_nodes | 1 | 1 |
| right_by_node | 416 | 416 |
| right_by_group | 407 | 407 |
| **Minutes of Muse** | 1.1 | 1.0 |
| **The program runs, seconds** | 1.16 | 0.58 |

- Decided by Muse, not by the task: For topographic_error, the second-best node is the distinct node with the smallest Euclidean distance; ties are broken by the smaller node number.
- Decided by Muse, not by the task: For the group clustering, ties in average inter-group distance are broken by the lexicographically smallest pair of group minimum node numbers, with groups ordered by their smallest node number.
- Decided by Muse, not by the task: Child names are sorted in ascending lexicographic order before assigning folds i mod 9.
- Example of Muse for quantization_error, is it what you mean? If two recordings have winner distances 2 and 4, the mean is 3, not 6.
- Example of Muse for topographic_error, is it what you mean? If 3 of 10 recordings have non-neighbour best and second-best nodes, the value is 0.3, not 3.
- Example of Muse for empty_nodes, is it what you mean? If exactly nodes 0, 3 and 24 win no recording, the value is 3.
- Example of Muse for right_by_node, is it what you mean? If folds give 1 and 2 correct predictions, the total is 3, not the per-fold average 1.5.
- Example of Muse for right_by_group, is it what you mean? If folds give 1 and 2 correct predictions, the total is 3, not the per-fold average 1.5.

The program to use is in `1_julia/test/`. Start it with `bash run.sh`.
