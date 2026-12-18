Module som_lab (already in the working folder, import it; do not rewrite it):

  load_iris() -> (X, Xz, y)          X raw (150x4), Xz z-scored, y species strings
  train_som(Xz, rows=8, cols=5, steps=10000, alpha=(0.5, 0.01),
            sigma=(3.0, 0.5), seed=42, record_every=0,
            init="data", init_scale=0.05) -> (W, info)
      W: (rows*cols, 4) weights; node k is at grid row k // cols, col k % cols
      init: starting weights. "data" = random data rows (the baseline),
            "uniform" = U(-init_scale, init_scale), "normal" = N(0, init_scale),
            "pca" = flat sheet on the first two principal components,
            or a NumPy array of shape (rows*cols, 4).
      The sample order depends only on seed, the same for every init.
      alpha and sigma are (start, end) of exponential decays.
      info["W0"]: starting weights, info["sample_idx"], info["bmus"]
      info["qe_trace"]: list of (step, QE) if record_every > 0
  schedule(t, steps, alpha, sigma) -> (a, s)   learning rate and radius at step t
  initial_weights(Xz, rows, cols, init, seed, init_scale=0.05) -> W0
  evaluate(Xz, W, y, rows, cols) -> dict(qe, te, nodes_used, nodes_total, purity)
  distances(Xz, W) -> (150, n_nodes) squared distances
  quantisation_error(d2), topographic_error(d2, cols), purity(d2, y)
  node_species(Xz, W, y) -> BMU node index for each sample
