- Baseline check: seed 11 with the defaults must give QE 2.6338 and TE 0.0633.
- One training run takes a few milliseconds (compiled), 1,000 seeds take about 5 seconds:
  use train_many and evaluate_many.
- Use the options of cells_lab (rows, cols, steps, alpha, sigma, seed, init) instead of writing
  your own training code. Give rows and cols to evaluate as well when you change them.
- QE can only be compared between maps of the same data with the same scaling and columns.
- Results depend on the seed. Seeds are cheap here: use at least 200 for a claim about a mean, a
  share or "most seeds", and compare two settings on the same seeds. Report the mean difference
  with its standard error; with 5 or 10 seeds small effects often come out the wrong way round.
