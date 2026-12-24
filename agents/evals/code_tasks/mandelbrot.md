Compute the Mandelbrot set in {language}, fast and with little memory.

Your files: {file} (the computation, in {language}) and plot.py (the picture, Python with NumPy and matplotlib or Pillow).

{file} does this, in double precision:
1. The full grid has 2000 rows i and 2000 columns j, both from 0. The point c in row i and column j has
   the real part x = -2 + 2.5 * j / 1999 and the imaginary part y = 1.25 - 2.5 * i / 1999. So row 0 is the top of the picture (y = 1.25).
2. The count of a point: start with z = 0 and repeat z = z^2 + c. The count is the number n (1, 2, ... 1000) of the first step after which |z| > 2. If that does not happen within 1000 steps, the point belongs to the set and its count is 0.
3. Write a simple version with plain loops and test it on a small grid (60 x 60 points of the same region). Then write a fast version, vectorised or with compiled loops, with up to {threads} threads. Both must give the same counts on the small grid.
4. Compute the full grid with the fast version. The RAM is shared with a large AI model, so stay under 1 GB (all processes together): work in blocks of rows, and never keep 2000 x 2000 floating-point or complex numbers at the same time. The whole program has to end within {limit} seconds. Faster is better, as long as the counts stay right.
5. Write these files:
   - counts.bin: the 4,000,000 counts of the full grid as unsigned 16-bit integers, little endian, row after row, row 0 first, and nothing else (8,000,000 bytes)
   - results.json: {"area": ..., "seconds": ...}, where area = share of the points with count 0, times 6.25, and seconds = the time of the fast version for the full grid

plot.py reads counts.bin and writes two pictures without axes, title or border:
- mandelbrot.png: exactly 2000 x 2000 pixels, one pixel for each point, row 0 at the top. The points of the set are black. The others are coloured by their count so that the fine structure shows: the counts 3, 10, 30 and 100 must have clearly different colours (a logarithmic scale does that)
- preview.png: the same picture with 600 x 600 pixels, to look at

What to expect: the true area is about 1.5066, and this grid gives between 1.50 and 1.52.

{note}

The test puts only {file} and plot.py into an empty folder and runs exactly this:
{commands}
