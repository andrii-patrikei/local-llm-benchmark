# centres | 0
Find all centres of period 15 of the Mandelbrot set.

1. For a complex number c let z(0) = 0 and z(n+1) = z(n)^2 + c. c is a centre of period 15 if z(15) = 0 and none of z(1) to z(14) is 0.
2. The list has to be complete: every centre exactly once, also the real ones and those with a negative imaginary part. Some of them lie extremely close to each other.
3. Every centre belongs to one component of the Mandelbrot set. The component is a disc if it is attached to a component with a smaller period, otherwise it is a cardioid.

results.json:
- count = number of centres
- real = number of centres on the real axis
- left = number of centres with a real part smaller than -1.3
- cardioids = number of centres whose component is a cardioid
- closest = the smallest distance between two different centres (relative error at most 1e-6)
- sum_abs = the sum of |c| over all centres (relative error at most 1e-10)

# orbits | 0
Find all periodic orbits of the Henon map up to period 16.

1. The map takes a point (x, y) to (1 - 1.4 * x^2 + y, 0.3 * x). Only points with real coordinates count.
2. An orbit of period p is a set of p different points that the map visits one after the other before it comes back to the first one. p is always the smallest such number.
3. The list has to be complete for every p from 1 to 16. All orbits count, no matter if they are stable or unstable and if they belong to the attractor or not.
4. The multiplier of an orbit is the eigenvalue with the larger absolute value of the derivative of the map applied p times, at a point of the orbit.

results.json:
- orbits = list of 16 numbers: the number of orbits of period 1, 2, ... 16
- points = number of points of all these orbits together
- strongest = the largest |multiplier| of the orbits of period 16 (relative error at most 1e-6)
- weakest = the smallest |multiplier| of the orbits of period 16 (relative error at most 1e-6)
- leftmost = the smallest x of all points of the orbits with period 2 to 16 (absolute error at most 1e-9)

# sponge | 1
Study the clusters in a long thin sponge without edges.

1. The sponge has cells (i, j, k) with i from 0 to 199999, j from 0 to 23 and k from 0 to 9. It is closed in all three directions: after the last cell of a direction the first one follows.
2. The number of a cell is n = (i * 24 + j) * 10 + k. The cell is filled if h(n) < 1320000000, otherwise it is empty. h(n) is worked out with whole numbers of 64 bits without a sign (everything mod 2^64): a = n + 1, a = a * 11400714819323198485, a = (a xor (a >> 30)) * 13787848793156543929, a = (a xor (a >> 27)) * 10723151780598845931, a = a xor (a >> 31), h(n) = a >> 32.
3. Two filled cells are neighbours if they share a face, also over the closed directions. A cluster is all that hangs together over neighbours.
4. A closed walk goes from cell to cell over neighbours inside of one cluster and ends where it began. Count its steps with their sign in every direction: (steps in i, steps in j, steps in k). The result is (200000 * a, 24 * b, 10 * c) with whole numbers a, b, c. (a, b, c) is the winding of the walk. A walk that does not go around the sponge has the winding (0, 0, 0).
5. The rank of a cluster is the number of linearly independent windings among all its closed walks: 0, 1, 2 or 3.

results.json:
- filled = number of filled cells
- clusters = number of clusters
- largest = number of cells of the largest cluster
- rank_1 = number of clusters with rank 1
- rank_2 = number of clusters with rank 2
- skew = number of clusters with rank 1 whose windings that are not (0, 0, 0) have at least two of the three numbers different from 0
- euler = the number of filled cells minus the number of pairs of neighbours, plus the number of squares of 4 filled cells (2 by 2 by 1, in all three positions), minus the number of cubes of 8 filled cells (2 by 2 by 2), also over the closed directions

# discs | 2
Measure the shape that 6000 overlapping discs cover together.

1. The discs have the numbers d = 0 to 5999. With h as below, disc d has its middle at x = h(3 * d) / 4294967296 * 1000, y = h(3 * d + 1) / 4294967296 * 1000 and the radius 2 + h(3 * d + 2) / 4294967296 * 10.
2. h(n) is worked out with whole numbers of 64 bits without a sign (everything mod 2^64): a = n + 1000001, a = a * 11400714819323198485, a = (a xor (a >> 30)) * 13787848793156543929, a = (a xor (a >> 27)) * 10723151780598845931, a = a xor (a >> 31), h(n) = a >> 32.
3. The shape is everything that is covered by at least one disc. The discs may reach over the square from 0 to 1000.
4. A piece is a part of the shape that hangs together. A hole is a part of the uncovered plane that hangs together and is completely surrounded by the shape. Holes can be extremely small, and all of them count.

results.json:
- area = area of the shape (relative error at most 1e-9)
- border = length of the whole border of the shape, with the borders of all holes (relative error at most 1e-9)
- pieces = number of pieces
- holes = number of holes
- hidden = number of discs of which no part lies on the border of the shape
- smallest_hole = area of the smallest hole (relative error at most 1e-4)

# recurrence | 3
Measure the recurrence plot of a long signal.

1. The signal has 120000 whole numbers. With h as below, w(0) = 0 and w(i) = w(i-1) + (h(i) mod 7) - 3 for i from 1 to 119999. Then s(i) = |((w(i) + 3 * (i mod 50)) mod 200) - 100|, where mod always gives a number from 0 to 199, also for negative numbers.
2. h(n) is worked out with whole numbers of 64 bits without a sign (everything mod 2^64): a = n + 2000001, a = a * 11400714819323198485, a = (a xor (a >> 30)) * 13787848793156543929, a = (a xor (a >> 27)) * 10723151780598845931, a = a xor (a >> 31), h(n) = a >> 32.
3. The places are v(i) = (s(i), s(i+7), s(i+14)) for i from 0 to N-1 with N = 119986. (i, j) is a recurrence if |i - j| > 25 and all three differences |s(i) - s(j)|, |s(i+7) - s(j+7)|, |s(i+14) - s(j+14)| are at most 4. i and j go over all places, so (i, j) and (j, i) are two points.
4. A diagonal line is a longest possible row of recurrences (i, j), (i+1, j+1), (i+2, j+2) and so on. A vertical line is a longest possible row of recurrences (i, j), (i, j+1), (i, j+2) and so on, with the same i.
5. A white line is a longest possible row (i, j), (i, j+1) and so on of points that are no recurrences, with a recurrence directly before it and directly after it. The band |i - j| <= 25 counts as no recurrences too, so a white line can go over it.

results.json:
- points = number of recurrences
- diagonal_points = number of points in diagonal lines with a length of at least 4
- longest_diagonal = length of the longest diagonal line
- entropy = minus the sum of p(l) * ln(p(l)) over all lengths l of at least 4 that occur, p(l) = the share of the diagonal lines of length l among all diagonal lines with a length of at least 4 (absolute error at most 1e-9)
- vertical_points = number of points in vertical lines with a length of at least 3
- longest_vertical = length of the longest vertical line
- white_lines = number of white lines
- longest_white = length of the longest white line

# ship | 0
Render a very deep zoom into the Burning Ship fractal.

1. For a point (cx, cy) let x = 0 and y = 0. Every step is new_x = x * x - y * y + cx and new_y = 2 * |x * y| + cy, both from the old x and the old y. The count of the point is the number of the first step after which x * x + y * y > 4. If that does not happen in the steps 1 to 20000, the count is 0.
2. The picture has 1800 columns (j = 0 to 1799) and 1200 rows (i = 0 to 1199). Its middle is
   mx = -1.734719155779997037975312432213776628165969307
   my = -0.053806594781158813245541692488060519781377837
   and its width is w = 2e-31. Column j lies at cx = mx + (j - 900) * w / 1800, row i lies at cy = my + (i - 600) * w / 1800.
3. The counts have to be those of exact arithmetic. Think about how many digits that needs. Some points are so chaotic that the last digits decide. They are left out of the test. Of all other points at least 99 percent have to be exactly right.

Write the file counts.bin: the 2160000 counts as whole numbers of 16 bits without a sign, little endian, row by row, row 0 first, every row from column 0 to 1799.

results.json: inside = number of points with count 0 (relative error at most 1 percent, because of the chaotic points)

# energies | 0
Work out the energy levels of a quantum particle in a potential with four endless channels.

1. The particle moves in the whole plane. The energy operator is H = -1/2 * (d^2/dx^2 + d^2/dy^2) + 1/2 * x^2 * y^2. In spite of the open channels along the axes all its energy levels are discrete.
2. Some levels are double: two independent states have exactly the same energy. A double level counts twice, everywhere below.
3. A finite basis or a finite grid gives values that are a bit wrong, and close to the channels they get better only slowly. Make sure that your values have settled, and that no level is missing.

results.json:
- levels = list of the 40 lowest energies in ascending order, double levels twice (absolute error at most 1e-5 for each)
- below_5 = number of states with an energy below 5
- doubles = number of double levels with an energy below 5 (here every double level counts once)
