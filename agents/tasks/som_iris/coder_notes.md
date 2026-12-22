- Baseline check: seed 42 with the defaults must give QE 0.3706 and TE 0.0267.
- One training run takes a few milliseconds (compiled), 1,000 seeds take seconds:
  use train_many and evaluate_many.
- Use som_lab's options (rows, cols, steps, alpha, sigma, seed, init) instead of
  writing your own training code.
- If you write your own training loop: som_lab draws rows*cols integers for the
  starting rows BEFORE the sample order, for every init. Keep that order, and show
  your version gives the same weights as som_lab (np.array_equal) before changing
  anything. Your own loop is about 25 times slower than som_lab.
- Results depend on the seed. Seeds are cheap here: use at least 200 for a claim about
  a mean, a share or "most seeds", and compare two settings on the same seeds. Report
  the mean difference with its standard error; with 5 or 10 seeds small effects often
  come out the wrong way round.
