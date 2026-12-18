Module fractal_lab (already in the working folder, import it; do not rewrite it):

  escape_count(c_re, c_im, max_iter) -> int        one point, Python double precision
  escape_count_decimal(c_re, c_im, max_iter, digits=50) -> int
      same in decimal arithmetic; pass c_re and c_im as STRINGS, e.g. "-0.75"
  grid(re_min, re_max, im_min, im_max, width, height, dtype=np.float64) -> (re, im)
      pixel centres, each of shape (height, width)
  mandelbrot(re_min, re_max, im_min, im_max, width, height, max_iter,
             dtype=np.float64) -> int32 array (height, width) of escape counts
  julia(c_re, c_im, re_min, re_max, im_min, im_max, width, height, max_iter,
        dtype=np.float64) -> same, for the Julia set of c
  escape_grid(z0_re, z0_im, c_re, c_im, max_iter, dtype=np.float64) -> counts
      general version (arrays broadcast)
      dtype=np.float32 does ALL arithmetic in single precision (complex64)
  zoom_view(c_re, c_im, width_re, aspect=1.0) -> (re_min, re_max, im_min, im_max)
  area_estimate(max_iter, n=600, view=FULL_VIEW) -> float
      share of non-escaping pixels on an n x n grid times the view's area
  inside_share(counts, max_iter) -> share of pixels with count == max_iter
  FULL_VIEW = (-2.0, 0.5, -1.25, 1.25)
