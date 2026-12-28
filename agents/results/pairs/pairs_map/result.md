# Both agree

Both languages give the same numbers.

| Result | 1_cpp | 2_python |
|---|---|---|
| looks | 4071 | 4071 |
| usual_by_node | 363 | 363 |
| usual_by_group | 260 | 260 |
| pairs_by_node | 414 | 414 |
| pairs_by_group | 404 | 404 |
| kappa | 0.8912874930443372 | 0.8912874930443372 |
| usual_groups_fold0 | [0, 0, 1, 1, 2, 0, 1, 1, 2, 2, 0, 1, 1, 2, 2, 3, 3, 2, 4, 4, | [0, 0, 1, 1, 2, 0, 1, 1, 2, 2, 0, 1, 1, 2, 2, 3, 3, 2, 4, 4, |
| pairs_groups_fold0 | [0, 0, 1, 2, 2, 0, 1, 1, 2, 2, 3, 3, 3, 4, 4, 5, 6, 3, 4, 4, | [0, 0, 1, 2, 2, 0, 1, 1, 2, 2, 3, 3, 3, 4, 4, 5, 6, 3, 4, 4, |
| **Minutes of Muse** | 6.5 | 6.2 |
| **The program runs, seconds** | 8.14 | 2.63 |

- Decided by Muse, not by the task: DFT is the unnormalized sum F(j)=sum_{i=0}^{399} y_i exp(-2*pi*i*j/400) for j=1..40; only |F(j)| is used.
- Decided by Muse, not by the task: Scaling is (value - mean) / standard deviation, separately for each of the 243 dimensions, using the training mean looks and the n-1 standard deviation.
- Decided by Muse, not by the task: After the 50 map rounds, assignments of training recordings, single looks and test recordings are recomputed with the final node values, not with the assignment from the last pre-renewal round.
- Decided by Muse, not by the task: Usual groups are numbered 0..6 in order of their smallest node.
- Decided by Muse, not by the task: For greedy joins in D and E, ties are broken by the lexicographically smaller pair of groups, with groups ordered by smallest node at that stage.
- Decided by Muse, not by the task: The log in the information in E.8 is the natural logarithm ln.
- Decided by Muse, not by the task: In E.8, group numbers from the agglomerative stage stay fixed during the local moves; groups are not renumbered after a move and an empty group is retained.
- Decided by Muse, not by the task: After a local move in E.8, continue with the next group for the same node; do not restart the pass.
- Decided by Muse, not by the task: Child names are sorted lexicographically as strings.
- Decided by Muse, not by the task: Eigenvalue clipping uses a symmetric eigendecomposition and reconstructs the matrix with negative eigenvalues set to 0.
- Decided by Muse, not by the task: The trace in E.3 is the trace of the eigenvalue-clipped T - kappa*I plus S, before the diagonal addition.
- Decided by Muse, not by the task: Kappa shares use unordered pairs of distinct training recordings: all different-child pairs for one share and all within-child pairs for the other share.
- Example of Muse for looks, is it what you mean? A recording of 400 values gives 1 look (start 0); 600 values gives 2 looks (starts 0 and 200); 599 values gives 1 look because the start-200 window is incomplete.
- Example of Muse for usual_by_node, is it what you mean? If two folds have 2 and 3 correct recordings, the summed total over those two folds is 5, not the mean 2.5 or a single fold's count.
- Example of Muse for usual_by_group, is it what you mean? If two folds have 2 and 3 correct recordings, the summed total over those two folds is 5, not the mean 2.5 or a single fold's count.
- Example of Muse for pairs_by_node, is it what you mean? If two folds have 2 and 3 correct recordings, the summed total over those two folds is 5, not the mean 2.5 or a single fold's count.
- Example of Muse for pairs_by_group, is it what you mean? If two folds have 2 and 3 correct recordings, the summed total over those two folds is 5, not the mean 2.5 or a single fold's count.
- Example of Muse for kappa, is it what you mean? Round kappas 0.3, 0.6 and 0.9 give a last kappa of 0.6; folds with last kappas 0.4 and 0.6 give a mean of 0.5, not the sum 1.0.
- Example of Muse for usual_groups_fold0, is it what you mean? If node 0 and node 1 are both in group 2 and node 2 is in group 0, the first three entries are [2, 2, 0].
- Example of Muse for pairs_groups_fold0, is it what you mean? If node 0 and node 1 are both in group 1 and node 2 is in group 3, the first three entries are [1, 1, 3].

The program to use is in `1_cpp/test/`. Start it with `bash run.sh`.
