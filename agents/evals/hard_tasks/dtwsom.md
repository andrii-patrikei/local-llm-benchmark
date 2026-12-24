Write a self-organizing map of movements in {language}. The movements have different lengths, so the distance is dynamic time warping, and a node learns along the warping path.

Your file: {file}

Input files, already in your folder:
- recordings.csv: header recording,kind,step,a,b, the recordings 0 to 89, one after the other. Every recording is one movement of 40 to 80 steps with two measurements a and b for every step. kind is its name
- start.csv: header recording, then 20 numbers of recordings
- order.csv: header recording, then 3600 numbers of recordings

{file} does this, in double precision:
1. The map has 4 rows and 5 columns, 20 nodes. Node k (0 to 19) lies in row k div 5 and column k mod 5, both from 0. The weights of a node are a movement of 48 steps, each with a and b.
2. Node k starts with recording start[k], stretched to 48 steps: if the recording has n steps (0 to n - 1), step i of the node (0 to 47) is the value of the recording at the place i * (n - 1) / 47, with a straight line between two neighbouring steps.
3. The distance of a node w and a recording x with n steps:
   - cost(i, j) is the squared Euclidean distance between step i of the node and step j of the recording: (difference of a)^2 + (difference of b)^2
   - only cells near the diagonal are allowed, those with 5 * |i * (n - 1) - j * 47| <= 47 * (n - 1)
   - S(0, 0) = cost(0, 0), and S(i, j) = cost(i, j) + the smallest of S(i-1, j-1), S(i-1, j) and S(i, j-1), as far as these cells exist and are allowed
   - the distance is the square root of S(47, n - 1)
4. The path goes from cell (47, n - 1) back to cell (0, 0), each time to that one of the three cells whose S is the smallest. If two are equal: (i-1, j-1) before (i-1, j) before (i, j-1).
5. Train 3600 steps, t = 0 to 3599, each with ONE recording x, number order[t]:
   - the best node is the one with the smallest distance to x (if two are equal, the lower number)
   - u = t / 3599, alpha = 0.5 * (0.02 / 0.5)^u and sigma = 2.5 * (0.4 / 2.5)^u, so both decay exponentially
   - h = exp(-d2 / (2 * sigma^2)) for every node, where d2 = (row of the node - row of the best node)^2 + (column of the node - column of the best node)^2
   - every node learns along its own path to x, the path with its weights before this step: m(i) is the mean of all points x[j] that lie on the path together with step i, and w[i] = w[i] + alpha * h * (m(i) - w[i])
6. With the final weights work out:
   - qe: the mean over all recordings of the distance to the best node
   - te: the share of recordings whose best and second best node are not direct neighbours. Direct neighbours lie side by side in a row or one above the other in a column, the diagonal does not count
   - nodes_used: the number of nodes that are the best node of at least one recording
   - purity: the share of recordings that belong to the most frequent kind of their node. If two kinds are equally frequent, only one of them counts
7. Write these files, with at least 12 significant digits:
   - weights.csv: header node,step,a,b, then node 0 to 19, each with the steps 0 to 47
   - nodes.csv: header recording,node,distance, then recording 0 to 89, each with its best node and the distance to it
   - results.json: {"qe": ..., "te": ..., "nodes_used": ..., "purity": ...}
