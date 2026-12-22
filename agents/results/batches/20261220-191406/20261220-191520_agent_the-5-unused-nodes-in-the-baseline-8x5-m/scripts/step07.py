import numpy as np, som_lab
from step05 import hull_dist

X, Xz, y = som_lab.load_iris()
vv = (y == 'versicolor') | (y == 'virginica')
V_vv = Xz[vv]
V_set = Xz[y == 'setosa']

diffs = []
for s in range(25):
    W, _ = som_lab.train_som(Xz, seed=s)
    bmu = som_lab.node_species(Xz, W, y)
    used = np.bincount(bmu, minlength=40) > 0
    dA = hull_dist(V_vv, W, iters=10000)
    dS = hull_dist(V_set, W, iters=10000)
    for tol in (1e-4, 1e-6):
        iu = (dA[~used] < tol).mean(); if_ = (dA[used] < tol).mean()
        diffs.append((s, tol, iu - if_))
    if s < 5:
        print(f"seed {s}: unused nodes -> in ver/vir hull {(dA[~used]<1e-6).sum()}/{(~used).sum()}, "
              f"in setosa hull {(dS[~used]<1e-6).sum()}; mean dist to vv hull unused {dA[~used].mean():.2f} vs used {dA[used].mean():.2f}")

import collections
by_tol = collections.defaultdict(list)
for s, tol, d in diffs: by_tol[tol].append(d)
for tol, ds in by_tol.items():
    ds = np.array(ds)
    print(f"tol {tol:g}: mean diff {ds.mean():+.4f}, seeds with diff>=+0.15: {(ds>=0.15).sum()}/25, all negative: {(ds<0).all()}")