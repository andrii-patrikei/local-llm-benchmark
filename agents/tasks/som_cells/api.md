Module cells_lab (already in the working folder, import it; do not rewrite it):

  load_cells() -> (X, Xz, y)          X raw (569x30), Xz z-scored, y diagnosis as strings
  train_som(Xz, rows=9, cols=6, steps=12000, alpha=(0.5, 0.02), sigma=(4.0, 0.5),
            seed=11, record_every=0, init="data", init_scale=0.05) -> (W, info)
      W: (rows*cols, n_features) weights; node k is at grid row k // cols, col k % cols
      init: starting weights. "data" = random data rows (the baseline),
            "uniform" = U(-init_scale, init_scale), "normal" = N(0, init_scale),
            "pca" = flat sheet on the first two principal components,
            or a NumPy array of shape (rows*cols, n_features).
      The sample order depends only on seed, the same for every init.
      alpha and sigma are (start, end) of exponential decays.
      The first argument can be any array of samples (other scaling, fewer rows or columns).
  train_many(Xz, seeds, **settings) -> Ws    one map per seed, in parallel;
      shape (len(seeds), rows*cols, n_features); settings as in train_som
  evaluate(Xz, W, y, rows, cols) -> dict(qe, te, nodes_used, nodes_total, purity)
  evaluate_many(Xz, Ws, y, rows, cols) -> the same dict with one array per metric
  distances(Xz, W) -> (n_samples, n_nodes) squared distances; .argmin(1) = best node
  quantisation_error(d2), topographic_error(d2, cols), purity(d2, y)
  schedule(t, steps, alpha, sigma) -> (a, s)   learning rate and radius at step t
