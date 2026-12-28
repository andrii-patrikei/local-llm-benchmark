# Both agree

Both languages give the same numbers.

| Result | 1_julia | 2_r |
|---|---|---|
| quantization_error | 2.341070605796949 | 2.3410706057969493 |
| topographic_error | 0.006944444444444444 | 0.006944444444444444 |
| empty_nodes | 1 | 1 |
| fold0_quantization_error | 2.340901201092685 | 2.3409012010926853 |
| right_by_node | 416 | 416 |
| right_by_group | 407 | 407 |
| **Minutes of Muse** | 2.1 | 1.1 |
| **The program runs, seconds** | 1.86 | 0.58 |

- Decided by Muse, not by the task: Second-best node is the distinct node with the smallest Euclidean distance; ties are broken by the smaller node number.
- Decided by Muse, not by the task: For hierarchical grouping, average distance is recomputed after each join as the mean Euclidean distance over all node pairs across the two groups, using the finished map node values.
- Decided by Muse, not by the task: Grouping tie-break: when several group pairs have exactly equal average distance, join the pair with the smallest smallest-node number first, then the smallest smallest-node number of the other group.
- Decided by Muse, not by the task: Child names are sorted lexicographically by Unicode code point, numbered from 0, and assigned to fold i mod 9.
- Decided by Muse, not by the task: Grouping stops after 18 joins, leaving exactly 7 groups.
- Example of Muse for topographic_error, is it what you mean? If 2 of 4 recordings have non-neighbour best and second-best nodes, the topographic error is 0.5, not 2 and not 50.
- Example of Muse for right_by_node, is it what you mean? If 3 of 4 test recordings get the right task by node, the count is 3, not the share 0.75.
- Example of Muse for right_by_group, is it what you mean? If 3 of 4 test recordings get the right task by group, the count is 3, not the share 0.75.

The program to use is in `1_julia/test/`. Start it with `bash run.sh`.
