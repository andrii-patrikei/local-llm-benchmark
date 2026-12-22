import numpy as np
from math import comb
X, Xz, y = som_lab.load_iris() if False else (None,)*3
import som_lab
X, Xz, y = som_lab.load_iris()

# seeds 0-9 means exactly as prediction states
te105 = [0.013,0.027,0.02,0.007,0.02,0.007,0.02,0.02,0.02,0.02]  # not allowed to retype; recompute
mask = np.isin(y, ["versicolor","virginica"])
def run(r,c,s):
    W,_ = som_lab.train_som(Xz, rows=r, cols=c, seed=s)
    res = som_lab.evaluate(Xz, W, y, r, c)
    d2 = som_lab.distances(Xz, W); bmu = d2.argmin(axis=1)
    mix = sum(int((bmu==n).sum()) for n in np.unique(bmu[mask])
              if {"versicolor","virginica"} <= set(y[bmu==n]))
    return res["te"], mix/100
t10 = np.array([run(10,5,s)[0] for s in range(10)])
print("10x5 seeds0-9 TE mean =", round(t10.mean(),4), " < 0.0267:", t10.mean() < 0.0267)
W42,_ = som_lab.train_som(Xz, rows=10, cols=5, seed=42)
r42 = som_lab.evaluate(Xz, W42, y, 10, 5)
print("10x5 seed42:", {k: round(r42[k],4) for k in ["qe","te","nodes_used","purity"]})

# sign tests over 20 seeds from previous run (recompute paired arrays)
def stats(r,c,s):
    te, mix = run(r,c,s); return te, mix
a8 = np.array([stats(8,5,s) for s in range(20)])
a10 = np.array([stats(10,5,s) for s in range(20)])
for j,name in [(0,"TE"),(1,"vcvg_mix")]:
    d = a10[:,j]-a8[:,j]
    neg, pos = int((d<0).sum()), int((d>0).sum())
    n = neg+pos
    p = 2*min(sum(comb(n,k) for k in range(0,neg+1)), sum(comb(n,k) for k in range(neg,n)))/2**n
    print(f"{name}: mean diff {d.mean():+.4f} sd {d.std(ddof=1):.4f}, neg={neg} pos={pos} tie={20-n}, sign-test p={p:.4f}")