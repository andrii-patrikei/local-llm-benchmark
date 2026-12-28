A self-organizing map of the movement tasks, tested on children that it has never seen.

movement.csv has 432 recordings of 54 children who did 7 movement tasks with a sensor on the back. Each line is one recording: the name of the child (child), the task from 1 to 7 (task), then 27 features. Every child has 8 recordings. The names of some features contain commas or quotation marks, the first line follows the usual CSV rules (RFC 4180).

Scaling, always: from every feature subtract the mean of the 8 recordings of the same child and divide by their standard deviation (n - 1). If this standard deviation is 0, the scaled values are 0.

The map has 5 x 5 nodes on a square grid, node number i = 5 * row + column, everything counted from 0. It is trained in batches and never sees a task. With n training recordings in the order of the file:
- Start: node i gets the values of training recording number floor(i * n / 25).
- 50 rounds, t = 0 to 49. In round t the width is s = 2.5 - 2 * t / 49. Every recording is given to its winner, the node with the smallest Euclidean distance (equal: the smaller node number). Then all nodes are renewed at the same time: node i becomes the weighted mean of all n recordings, the weight of a recording is exp(-d^2 / (2 * s^2)), where d is the straight distance on the grid between node i and the winner of that recording.

Part 1, one map with all 432 recordings:
- The quantization error is the mean Euclidean distance between a recording and its winner on the finished map.
- The topographic error is the share of recordings whose best and second best node are not neighbours. Nodes that touch at a side or at a corner are neighbours.

Part 2, children that the map has not seen. Sort the names of the children and number them from 0, child number i belongs to fold i mod 9. For each fold train a map on the other 48 children, with the same rules. Then:
- By node: every node gets the task that is most frequent among the training recordings that it wins (equal: the smaller task). A test recording gets the task of its winner. If that node has not won any training recording, the test recording counts as wrong.
- By group: join the 25 nodes into 7 groups. Begin with 25 groups of one node and always join the two groups with the smallest average distance, that is the mean of the Euclidean distances between the values of all pairs with one node from each group. Every group gets the task that is most frequent among the training recordings that its nodes win (equal: the smaller task). A group without training recordings gives only wrong answers.

Give these results, with exactly these names:
- quantization_error and topographic_error: part 1
- empty_nodes: how many of the 25 nodes in part 1 win no recording
- right_by_node: how many of all 432 recordings get the right task in part 2, by node
- right_by_group: the same by group
