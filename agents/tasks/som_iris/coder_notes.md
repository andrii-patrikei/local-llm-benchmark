- Baseline check: seed 42 with the defaults must give QE 0.3706 and TE 0.0267.
- One training run takes about 0.3 s.
- Use som_lab's options (rows, cols, steps, alpha, sigma, seed, init) instead of
  writing your own training code.
- If you write your own training loop: som_lab draws rows*cols integers for the
  starting rows BEFORE the sample order, for every init. Keep that order, and show
  your version gives the same weights as som_lab (np.array_equal) before changing
  anything.
- Results depend on the seed: for a general claim use at least 5 seeds (10 or more
  if the effect is small).
