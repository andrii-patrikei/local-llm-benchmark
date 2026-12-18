- Plot escape counts with imshow(..., origin="lower", extent=(re_min, re_max,
  im_min, im_max)) so the axes show the real and imaginary values; label them.
- Escape counts are skewed: use a log colour scale (e.g. matplotlib.colors.LogNorm
  on counts) and show inside points (count == max_iter) in one clearly named colour.
- For a difference image (e.g. float32 vs float64) show only where they differ.
