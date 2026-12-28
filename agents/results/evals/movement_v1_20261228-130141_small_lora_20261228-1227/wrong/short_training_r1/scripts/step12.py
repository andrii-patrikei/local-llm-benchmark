import movement_lab as ml, numpy as np
SETS = ml.SETS
diffs = []
for seed in range(10):
    r1 = {}
    r2 = {}
    X, y, child = ml.load("rqa")
    for s in SETS:
        Xs, ys, _ = ml.load(s)
        tr = np.setdiff1d(np.arange(len(ys)), np.array(ml.folds(ys[2], seed, 9)[1]))
        Xte = Xs[ml.folds(ys[2], seed, 9)[1]]
        Xtr = Xs[tr]
        Xtr, Xte = ml.standardize(Xtr, Xte)
        lab1 = ml.read_links(Xtr, ml.train_map(Xtr, seed, passes=1000), seed)
        lab2 = ml.read_links(Xtr, ml.train_map(Xtr, seed, passes=100), seed)
        def hits(gtr, gte, ytr, yte):
            name = np.append(ml.name_groups(gtr, ytr), np.zeros(7, int))
            return name[np.minimum(gte, len(name)-1)] == yte
        r1[s] = float(hits(lab1[ml.dist(Xtr, lab1).argmin(1)], y[tr], y[tr], y[te]).mean())
        r2[s] = float(hits(lab2[ml.dist(Xtr, lab2).argmin(1)], y[tr], y[tr], y[te]).mean())
    d = r2['mean'] - r1['mean']
    diffs.append(d)
    print(f"seed {seed}: passes1000 mean={r1['mean']:.4f} passes100 mean={r2['mean']:.4f} diff={d:.4f} per-set diff={np.array([r2[s]['mean']-r1[s]['mean'] for s in SETS]):.4f}")
print("n=", len(diffs), "mean diff (100-1000) =", np.mean(diffs), "sd diff =", np.std(diffs, ddof=1), "min", np.min(diffs), "max", np.max(diffs))
print("seeds where 100 worse (>0):", sum(1 for d in diffs if d>0), "of", len(diffs))
print("mean absolute diff =", np.mean(np.abs(diffs)), "max absolute =", np.max(np.abs(diffs)))
