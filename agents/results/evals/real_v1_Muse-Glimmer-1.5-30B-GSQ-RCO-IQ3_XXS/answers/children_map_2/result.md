# Two of three agree

Two of three programs agree.

| Result | 1_cpp | 2_python | 3_cpp |
|---|---|---|---|
| quantization_error | none | 2.3410706057969493 | 2.3410706057969493 |
| topographic_error | none | 0.006944444444444444 | 0.006944444444444444 |
| empty_nodes | none | 1 | 1 |
| right_by_node | none | 416 | 416 |
| right_by_group | none | 407 | 407 |
| **Minutes of Muse** | 1.1 | 0.8 | 0.7 |
| **The program runs, seconds** | 1.59 | 0.34 | 1.43 |

- 1_cpp is the odd one: results.json cannot be read: Expecting ',' delimiter: line 3 column 3 (char 47)
- Decided by Muse, not by the task: Scaling is applied per child to all 8 recordings of that child before any train/test split, using the mean and the n-1 standard deviation over those 8 recordings; a zero standard deviation gives scaled values of 0.
- Decided by Muse, not by the task: For each fold in Part 2, the training set consists of the recordings of the other 48 children in their original file order, with n = 384 for initialization and training.
- Decided by Muse, not by the task: The second-best node is a distinct node with the second-smallest Euclidean distance; distance ties are broken by the smaller node number, as for the winner.
- Decided by Muse, not by the task: In the hierarchical grouping, distances are computed from the final trained node values in scaled feature space, averaged over all cross-group node pairs; ties between group pairs are broken by choosing the pair with the lexicographically smallest pair of minimum node numbers in the two groups.
- Example of Muse for quantization_error, is it what you mean? Three recordings with winner distances 2, 3 and 4 give quantization_error 3, not 9.
- Example of Muse for topographic_error, is it what you mean? Three recordings, one of which has non-neighbour best and second-best nodes, give topographic_error 1/3, not 1.
- Example of Muse for empty_nodes, is it what you mean? If 23 nodes win at least one recording and 2 win none, empty_nodes is 2.
- Example of Muse for right_by_node, is it what you mean? The count is summed over all 9 folds and all 432 recordings, not averaged per fold or expressed as a percentage.
- Example of Muse for right_by_group, is it what you mean? The count is summed over all 9 folds and all 432 recordings, not averaged per fold or expressed as a percentage.

The program to use is in `2_python/test/`. Start it with `bash run.sh`.
