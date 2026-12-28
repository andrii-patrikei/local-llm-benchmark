Is a map that grows from small to large really better than a normal one, also against a fair rival?

digits.csv has 600 pictures of handwritten digits. The first 64 columns are the pixels (0 to 16), the last column is the digit as a text like d7. It is not used here. The pixels are not scaled.

All maps are square with n x n nodes, node number = n * row + column, counted from 0, and are trained in batches. One round of width s: every picture is given to its winner, the node with the smallest Euclidean distance (equal: the smaller node number). Then all nodes are renewed at the same time: each node becomes the weighted mean of all 600 pictures, the weight of a picture is exp(-d^2 / (2 * s^2)), where d is the straight distance on the grid between the node and the winner of that picture. If a stage has R rounds and goes from width a to width b, round t = 0 to R - 1 has the width a + (b - a) * t / (R - 1).

Start values of a map with N nodes that does not come from a smaller map: node i gets the pixels of picture number floor(i * 600 / N), pictures counted from 0 in the order of the file.

- Normal map: 16 x 16 nodes, 40 rounds, width from 8 to 0.5.
- Growing map: 4 x 4 nodes, 10 rounds, width from 2 to 0.5. Then it grows to 8 x 8: the node at row r and column c of the new map gets the values of the node at row floor(r / 2) and column floor(c / 2) of the old one. 10 rounds, width from 2 to 0.5. Then it grows in the same way to 16 x 16, 10 rounds, width from 2 to 0.5.
- Fair rival: the normal map with only 13 rounds, width from 8 to 0.5. It costs about as much work as the growing map.

The work is the number of distances between a picture and a node that a simple program calculates in the training: in each round the number of pictures times the number of nodes. The calculation of the errors at the end does not count.

Give these results, with exactly these names:
- work_normal, work_growing, work_rival: the work of the three maps
- error_normal, error_growing, error_rival: the quantization error of the three finished 16 x 16 maps, the mean Euclidean distance between a picture and its winner
- empty_normal, empty_growing, empty_rival: how many of the 256 nodes of the finished map win no picture
