Does a species get more room on a self-organizing map if the map sees it more often?

iris.csv has 150 flowers, 4 measurements and the species, 50 flowers of each. Scale each measurement over the 150 flowers: subtract the mean, divide by the standard deviation (n - 1).

Random numbers, so that every program gets the same map: a state x starts with the seed. Each new number is made by x = (1103515245 * x + 12345) mod 2^31, and the number is u = x / 2^31.

The map has 8 rows and 5 columns, node number i = 5 * row + column, counted from 0. For one seed:
1. Start values: for node 0 to 39, and in each node for measurement 1 to 4, take the next u. The value is low + u * (high - low), where low and high are the smallest and the largest scaled value of this measurement.
2. There is a list of flowers. List A has the 150 flowers in the order of the file. List B has the same 150 flowers and after them the 50 setosa flowers three more times, in the order of the file, so 300 entries.
3. 10,000 steps, t = 0 to 9999. Take the next u and then the flower at place floor(u * length of the list), counted from 0. The winner is the node with the smallest Euclidean distance to the flower (equal: the smaller node number). Every node moves towards the flower by a * h of the difference, where a = 0.5 - 0.49 * t / 9999, s = 3 - 2.5 * t / 9999, h = exp(-d^2 / (2 * s^2)), and d is the straight distance on the grid between the node and the winner.
4. Then each of the 150 flowers, each one once also for list B, is given to its winner on the finished map. A node belongs to a species if this species has more flowers on it than each other species. Nodes without flowers and nodes with a tie belong to nobody.

Do this for the seeds 1 to 20, with list A and with list B. Every map starts new with its seed.

Give these results, with exactly these names:
- setosa_nodes_a: the number of nodes that belong to setosa with list A, added over the 20 maps
- setosa_nodes_b: the same with list B
- others_nodes_a and others_nodes_b: the number of nodes that belong to one of the other two species, added over the 20 maps
- quantization_error_a and quantization_error_b: the mean Euclidean distance between a flower and its winner, over the 150 flowers, then the mean over the 20 maps
- maps_with_more: in how many of the 20 seeds setosa has more nodes with list B than with list A
