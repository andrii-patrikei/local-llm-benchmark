import movement_lab as ml, numpy as np
SETS = ml.SETS
diffs = []
for seed in range(10):
    r1 = ml.score(ml.robust_links, seeds=(seed,))
    # robust_links takes passes as keyword in train_map, score does not
    r2 = ml.score(ml.robust_links, seeds=(seed,))  # placeholder
    # compute manually: train with passes=100 then read_links
    X, y, child = ml.load("rqa")
    W1 = ml.train_map(X, seed, passes=1000)
    lab1 = ml.read_links(X, W1, seed)
    g1 = lab1[ml.dist(X, W1).argmin(1)], lab1[ml.dist(X, W1).argmin(1)]
    # compute r2 via train passes=100
    W2 = ml.train_map(X, seed, passes=100)
    lab2 = ml.read_links(X, W2, seed)
    g2 = lab2[ml.dist(X, W2).argmin(1)], lab2[ml.dist(X, W2).argmin(1)]
    # hits helper
    def hits(gtr, gte, ytr, yte):
        name = np.append(ml.name_groups(gtr, ytr), np.zeros(7, int))
        return name[np.minimum(gte, len(name)-1)] == yte
    r2 = {s: float(hits(g2, y, ytr, yte).mean()) for s, ytr, yte in [(s, y[ml.folds(child, seed, 9)[0]], y[ml.folds(child, seed, 9)[1]]) for s in range(1)]}
    # Actually simpler: just train and read_links per seed per set
    print("seed", seed, "r1 mean", r1['mean'], "r2 mean", r2['mean'], "diff", r2['mean']-r1['mean'])
