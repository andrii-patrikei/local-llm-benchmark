# Two of three agree

Two of three programs agree.

| Result | 1_cpp | 2_python | 3_cpp |
|---|---|---|---|
| quantization_error | none | 2.341070605796949 | 2.3410706057969493 |
| topographic_error | none | 0.006944444444444444 | 0.006944444444444444 |
| empty_nodes | none | 1 | 1 |
| right_by_node | none | 416 | 416 |
| right_by_group | none | 407 | 407 |
| **Minutes of Muse** | 0.8 | 0.6 | 0.6 |
| **The program runs, seconds** | 1.5 | 0.35 | 1.54 |

- 1_cpp is the odd one: results.json cannot be read: Expecting ',' delimiter: line 3 column 3 (char 47)
- Decided by Muse, not by the task: Training recording numbers are 0-based in the order given in the file, preserving file order after filtering for a fold.
- Decided by Muse, not by the task: Second-best node is the next node after the winner when nodes are ordered by Euclidean distance ascending, then by node number ascending.
- Decided by Muse, not by the task: Hierarchical grouping uses average linkage; on ties for the smallest average distance, merge the pair whose groups have the smallest smallest-node numbers, compared lexicographically.
- Decided by Muse, not by the task: Scaling for every child uses that child's 8 recordings in the file, with standard deviation using denominator n-1 = 7; a zero standard deviation gives scaled value 0.
- Example of Muse for quantization_error, is it what you mean? If two recordings have distances 2 and 4 to their winners, the quantization error is (2+4)/2 = 3.0, not 6.
- Example of Muse for topographic_error, is it what you mean? If 4 recordings are evaluated and 1 has best and second-best nodes that are not neighbours, the topographic error is 1/4 = 0.25, not 1.
- Example of Muse for right_by_node, is it what you mean? This is a count out of 432, not a share: 10 correct recordings gives 10, not 10/432.
- Example of Muse for right_by_group, is it what you mean? This is a count out of 432, not a share: 10 correct recordings gives 10, not 10/432.

The program to use is in `2_python/test/`. Start it with `bash run.sh`.
