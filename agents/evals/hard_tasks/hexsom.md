Write a self-organizing map on a hexagonal grid without edges in {language}, and join its nodes into groups.

Your file: {file}

Input files, already in your folder:
- states.csv: header a,b,c,d,e, then 1500 rows with five measurements each
- start_nodes.csv: header row, then 120 row numbers of states.csv. The rows are counted from 0, the header does not count

{file} does this, in double precision:
1. Z-score each of the 5 measurements: minus the mean, divided by the standard deviation (divide by n = 1500, not by n - 1).
2. The map has 10 rows and 12 columns, 120 nodes. Node k (0 to 119) lies in row r = k div 12 and column c = k mod 12, at the place x = c + 0.5 * (r mod 2), y = r * sqrt(3) / 2. So every second row is shifted to the right by half a node.
3. The grid has no edges: it goes on at the other side, like the skin of a ring. The same node comes again every 12 in x and every 10 * sqrt(3) / 2 in y. The distance D of two nodes is the smallest straight distance between them over all these copies. Two nodes are neighbours if D = 1. Every node has exactly 6 neighbours.
4. The start weights of node k are the z-scored values of row start_nodes[k].
5. Train in 60 rounds, t = 0 to 59, with sigma = 4 * (0.5 / 4)^(t / 59). One round:
   - find the best node of every row: the smallest Euclidean distance to the weights (if two are equal, the lower number)
   - then all nodes get new weights at the same time: w[k] = the sum over all rows i of h * x[i], divided by the sum over all rows i of h, where h = exp(-D^2 / (2 * sigma^2)) and D is the distance on the grid between node k and the best node of row i
6. With the final weights find the best and the second best node of every row once more, and work out:
   - qe: the mean Euclidean distance from a row to its best node (z-scored units)
   - te: the share of rows whose best and second best node are not neighbours
   - nodes_used: the number of nodes that are the best node of at least one row
   - u of a node: the mean Euclidean distance between its weights and the weights of its 6 neighbours
7. Join the nodes into 6 groups. At the start every node is a group of its own. In every step join two groups into one, until 6 are left. Only groups that touch may be joined: at least one node of one group is a neighbour of a node of the other. Of all pairs that touch take the one with the smallest cost = A * B / (A + B) * (the squared Euclidean distance between the mean weights of the two groups), where A and B are the numbers of nodes in the two groups, and the mean weights of a group are the mean over its nodes. Every node counts the same, no matter how many rows it has.
   At the end number the groups: the group with node 0 is group 0, the group with the smallest node that is not in group 0 is group 1, and so on.
8. Write these files, with at least 12 significant digits:
   - nodes.csv: header node,w1,w2,w3,w4,w5,u,group, then node 0 to 119
   - rows.csv: header row,node, then row 0 to 1499, each with its best node
   - results.json: {"qe": ..., "te": ..., "nodes_used": ..., "last_cost": the cost of the last pair that was joined}
