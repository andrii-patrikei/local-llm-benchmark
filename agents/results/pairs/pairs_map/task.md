A new self-organizing map for raw movement recordings (the pairs map) against the usual one, on children that the maps have never seen.

movement_raw.csv has the raw signals of 54 children, 100 values per second, 944,345 lines after the header: child, activity (1 to 8), then six channels ax, ay, az (acceleration) and gx, gy, gz (rotation). All lines of one child and one activity follow each other and are one recording, so there are 432 recordings, 8 for each child. Activity 8 is a repetition of activity 2, so its task is 2. All others: task = activity.

"Mean", "standard deviation" (always n - 1) and "covariance" (n - 1) are the usual ones. Ties always go to the smaller number. Everything is counted from 0.

A. Looks. Cut each recording into windows of 400 values, starting at 0, 200, 400 and so on, only complete windows. For each window and channel: subtract the mean of the window, multiply value i with H(i) = 0.5 - 0.5 * cos(2 * pi * i / 400), take the discrete Fourier transform and for the frequencies j = 1 to 40 the number log10(|F(j)|^2 / (100 * sum of all H(i)^2) + 0.000001). One look has 243 numbers: 40 for ax, 40 for ay, 40 for az, 40 for gx, 40 for gy, 40 for gz, and then the means of ax, ay and az in this window.
The mean look of a recording is the mean of its looks.

B. Test. Sort the names of the children and number them from 0, child number i belongs to fold i mod 9. For each fold the maps learn from the N = 384 recordings of the other 48 children, in the order of the file, and are tested with the 48 recordings of the fold. Scale each of the 243 numbers with the mean and the standard deviation of the N mean looks of the training recordings. The same scaling is used for the test recordings and for all single looks. Below, x is always scaled.

C. A map has 5 x 5 nodes on a square grid, node number i = 5 * row + column. Start: node i gets the values of the mean look of training recording number floor(i * N / 25). 50 rounds, t = 0 to 49, with the width s = 2.5 - 2 * t / 49. In a round each training recording is given to the node with the smallest distance. Then all nodes are renewed at the same time: node i becomes the weighted mean of all N mean looks, the weight is exp(-d^2 / (2 * s^2)), where d is the straight distance on the grid between node i and the node of that recording.

D. The usual map uses the Euclidean distance. Then join its 25 nodes into 7 groups: always join the two groups with the smallest average distance, that is the mean of the Euclidean distances between the values of all pairs with one node from each group.

E. The pairs map uses the squared distance (x - w)' * inverse(R) * (x - w) between a look x and a node w, everywhere where it needs a distance, also between two nodes. It is made in three rounds. R is a 243 x 243 matrix:
1. T = covariance of the N training mean looks. I = the sum over all training recordings of (x - m)(x - m)', where m is the mean of the training mean looks of the same child, divided by (N - 48).
2. S = the sum over all L single looks of the training recordings of (q - x)(q - x)', where x is the mean look of the recording of q, divided by (L - N), and then divided by (L / N).
3. Take T - kappa * I, calculate its eigenvalues, set the negative ones to 0 and put the matrix together again. Add S. Add 0.03 * (trace of this sum / 243) to every element of the diagonal. This is R. In the first round kappa = 1.
4. Train the map as in C with this distance. Each training recording and each of the L single looks gets its nearest node.
5. Walks: C(a, b) is a 25 x 25 matrix, at first 0. For each training recording with n >= 2 looks, let v(a) be the number of its looks on node a. Add v(a) * v(b) / (n * (n - 1)) for a not equal to b, and v(a) * (v(a) - 1) / (n * (n - 1)) for a = b.
6. Closeness: D(a, b) is the squared distance (with inverse(R)) between the nodes a and b. For each node take the smallest D to another node, h is the median of these 25 numbers. K(a, b) = exp(-D(a, b) / (2 * h)) for a not equal to b, K(a, a) = 0. Divide each row of K by its sum and multiply row a with (number of training recordings on node a + 0.000000001). Then add the transposed matrix.
7. J = C / (sum of C) + 0.2 * K / (sum of K). Make J symmetric (mean of J and its transposed) and divide it by its sum.
8. Groups: for a division of the nodes into groups, G(p, q) is the sum of J(a, b) with a in group p and b in group q, and r(p) is the sum of row p of G. The information is the sum of G * log(G) over all elements larger than 0, minus 2 times the sum of r * log(r) over all r larger than 0. Begin with 25 groups of one node. Always join the two groups whose joining gives the largest information, until 7 are left. Number the groups in the order of their smallest node. Then go through the nodes 0 to 24, and for each node through the groups 0 to 6: if moving the node into this group makes the information larger by more than 0.000000000001, do it at once and go on from there. Repeat whole passes until one pass changes nothing.
9. New kappa: k = (1 - share of pairs of two training recordings of different children that lie in the same group) / max(0.2, 1 - share of pairs of two different training recordings of the same child that lie in the same group). After round 1 kappa = k of round 1. After round 2 kappa = the mean of the k of rounds 1 and 2. After round 3 kappa = the mean of all three. The matrix, map and groups of round 3 are used for the test.

F. The answer for a test recording: its mean look goes to the nearest node. By node: the answer is the most frequent task among the training recordings on that node. By group: the most frequent task among the training recordings on all nodes of the group of that node. If there are no training recordings, the answer is wrong.

Give these results, with exactly these names, always added over the 9 folds (of 432):
- looks: the number of all looks of the 432 recordings
- usual_by_node and usual_by_group: how many test recordings are right with the usual map
- pairs_by_node and pairs_by_group: how many are right with the pairs map
- kappa: the mean of the last kappa of the 9 folds
