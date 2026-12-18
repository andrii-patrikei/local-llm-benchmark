Experiment: escape-time fractals, the Mandelbrot set and Julia sets, computed with
the fractal_lab module.

Rules used everywhere (do not change them unless the hypothesis is about them):
- z_0 = 0 for the Mandelbrot set (the pixel is c); for a Julia set z_0 is the pixel
  and c is fixed. z_{n+1} = z_n^2 + c.
- The escape count is the first n >= 1 with |z_n| > 2 (strictly greater). If that
  never happens within max_iter steps, the count is max_iter and the point counts as
  inside the set.
- Images have shape (height, width); row 0 is the lowest imaginary value, column 0
  the lowest real value; pixel centres come from numpy.linspace (ends included).

Baseline facts (computed with fractal_lab):
- Full view: real -2 to 0.5, imaginary -1.25 to 1.25 (area 6.25).
- Area estimate with max_iter 1000 on a 600 x 600 grid: 1.5052 (the published
  value of the Mandelbrot area is about 1.5066).
- Known points: c = 0 and c = -1 are inside; c = 1 escapes at n = 3; c = 2 at n = 2.
- A 600 x 600 image with max_iter 1000 takes about 1-2 seconds.
- Everything is deterministic: no random seeds are involved.
