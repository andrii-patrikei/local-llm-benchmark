# centres
Draw where the 16,365 centres of period 15 of the Mandelbrot set lie.

centres.csv has the columns real and imag, one centre per line. A centre is a complex number c.

- Every centre is one small point at (real, imag). All 16,365 have to be drawn.
- Behind the points the Mandelbrot set itself is seen as a quiet shape, so that one sees what the points belong to. Work it out yourself.
- One unit is equally long on both axes.
- The points lie extremely close together. If check_figure says that points are on top of others, that is no mistake here.

# orbits
Draw all periodic points of the Henon map (x, y) -> (1 - 1.4 * x^2 + y, 0.3 * x) up to period 16.

orbits.csv has the columns period, x and y, one point per line, 4,384 points with the periods 1 to 16. There is none with period 3 or 5.

- Every point is drawn at (x, y). Its colour says its period: the same period always has the same colour, two different periods never have the same one. A colour bar or a legend explains the colours.
- The few points with short periods must not disappear under the many with long periods.
- Behind them, in grey, the path of one chaotic orbit of the map (at least 20,000 steps from (0.1, 0.1), without the first 100).
- If check_figure says that points are on top of others, that is no mistake here.

# discs
Draw how 6,000 overlapping discs lie on top of each other.

discs.csv has the columns x, y and r: the middle and the radius of every disc, one disc per line.

- Work out a grid of 1000 rows and 1000 columns over the square from 0 to 1000. The cell in row i and column j covers y from i to i + 1 and x from j to j + 1. Its value is the number of discs that contain the middle of the cell (x = j + 0.5, y = i + 0.5; exactly on the edge counts as inside).
- The picture shows this grid with a colour bar. Places that no disc covers are easy to see.
- One unit is equally long on both axes.

# recurrence
Draw a recurrence plot: when does a signal come back to where it was before?

signal.csv has the columns i and s, 1,014 lines with i from 2000 to 3013.

- For the moments i and j from 2000 to 2999 the distance is D(i, j) = the largest of |s(i) - s(j)|, |s(i+7) - s(j+7)| and |s(i+14) - s(j+14)|.
- The picture shows the grid of 1000 x 1000 distances, i on the x axis and j on the y axis. The middle of the cell for (i, j) lies exactly at x = i, y = j.
- Small distances stand out clearly, large ones are quiet. The colour may go over a function of the distance and may stop at a largest value, but it never goes the other way round in between. A colour bar explains it.
- One unit is equally long on both axes.

# energies
Draw six states of a quantum particle that lives in the potential x^2 * y^2 / 2.

states.npy has the shape (6, 201, 201). states[n, a, b] is the probability density of state n at the point x = -8 + 0.08 * b, y = -8 + 0.08 * a. energies.csv has the columns n and energy.

- One picture with 2 rows and 3 columns of panels, state 0 to 5 in reading order. The title of every panel names the energy with two digits after the point.
- Every panel shows all 201 x 201 values of its state. The middle of every cell lies exactly at its point (x, y).
- Every panel has its own scale for the brightness, so no colour bar is needed. The colour may go over a function like a root, so that the faint parts are seen too.
- One unit is equally long on both axes.

# ship
Draw a very deep zoom into the Burning Ship fractal.

ship.npy has 1200 rows and 1800 columns. Every number says after how many steps the point has escaped. 0 means: it has not escaped, it belongs to the inside.

- The whole picture is only 2e-31 wide, too small for normal numbers. So the axes show the distance from the middle in units of 1e-31: column j lies at x = (j - 900) / 900, row i lies at y = (i - 600) / 900. The middle of the cell lies exactly there.
- All counts are drawn, and one sees the structure everywhere: most counts lie close together (half of them below 500), a few go up to 20,000. A colour bar explains the counts. A larger count never goes back to the colour of a smaller one.
- The inside has a colour of its own that no count has.
- One unit is equally long on both axes.
