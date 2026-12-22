Module movement_lab (already in the working folder, import it; do not rewrite it):

  SETS = ("rqa", "autocorr", "spectr", "mix", "tsfresh")
  load(name) -> (X, y, child)      one feature set: X (432 x 27), task 1..7, child names
  folds(child, seed, k=9) -> list of k row lists; no child is in two of them
  standardize(A, B) -> both scaled with the mean and sd of A
  score(cluster, sets=SETS, seeds=range(3)) -> dict: accuracy per set and "mean"
      cluster(Ztr, Zte, seed) -> (group of each training row, group of each test row),
      at most 7 groups, never sees a label
  train_map(Z, seed, size=5, robust=True, passes=1000, alpha=(0.05, 0.01)) -> W
      prototypes (size*size x 27) of a map on a hexagonal grid; robust=False: classical
  lattice(size) -> distances between the nodes on the grid
  dist(A, B, manhattan=True) -> distances between rows; dist(Z, W).argmin(1): best nodes
  links(Z, W) -> matrix: how many rows have nodes i and j as best and second-best node
  read_prototypes(W, manhattan=True) -> group of each node (k-medoids, the article)
  read_links(Z, W, seed) -> group of each node (spectral clustering of links)
  pam(D, k=7), kmeans(U, k, seed) -> (labels, centres), top_vectors(A, k) -> (values,
      vectors, scale) of a similarity matrix, unit_rows(U)
  complete methods, all cluster(Ztr, Zte, seed): classical_map, robust_map,
      robust_links, vote_links (ten short maps vote), kmeans_7 and spectral_7 (no map)
  name_groups(groups, y), hits(gtr, gte, ytr, yte)   what score uses inside
