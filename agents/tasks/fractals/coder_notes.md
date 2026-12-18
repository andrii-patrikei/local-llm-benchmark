- Baseline check: escape_count(1, 0, 500) must be 3 and escape_count(-1, 0, 500)
  must be 500 (inside).
- A 600 x 600 Mandelbrot image with max_iter 1000 takes about 1-2 s; cost grows with
  width x height x max_iter (inside points cost the full max_iter).
- Results are deterministic: no seeds. Instead check that a conclusion survives a
  change of grid size, max_iter or precision where that matters.
- Precision: float64 is the default. dtype=np.float32 switches ALL arithmetic to
  single precision. For a high-precision reference use escape_count_decimal with
  coordinates given as strings (repr(float(x)) for a float).
- "Exactly equal" means np.array_equal; report how many pixels differ, not only a
  share.
- Keep the escape rule (|z| > 2, strictly) unless the hypothesis is about it.
