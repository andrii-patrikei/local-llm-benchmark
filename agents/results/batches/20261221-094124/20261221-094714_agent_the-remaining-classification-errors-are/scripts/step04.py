import som_lab, numpy as np
from collections import Counter
X, Xz, y = som_lab.load_iris()
sp = sorted(set(y))
conf=0; vhalf=0; tot=Counter(); pairs=Counter()
for seed in range(20, 40):
    W, info = som_lab.train_som(Xz, seed=seed)
    d2 = som_lab.distances(Xz, W)
    bmu = np.argmin(d2, axis=1)
    mism = Counter()
    for node in np.unique(bmu):
        idx = bmu == node
        u, c = np.unique(y[idx], return_counts=True)
        maj = u[np.argmax(c)]
        bad = idx & (y != maj)
        for s in y[bad]:
            mism[s] += 1; pairs[(s, maj)] += 1
    n_mis = sum(mism.values())
    tot.update(mism)
    if mism['setosa'] == 0: conf += 1
    if n_mis > 0 and mism['virginica'] * 2 >= n_mis: vhalf += 1
print("seeds 20-39: no-setosa-mismatch seeds:", conf, "/20; >=half virginica:", vhalf, "/20")
print("total mismatches by species:", dict(tot), "sum:", sum(tot.values()))
print("setosa share:", tot['setosa']/sum(tot.values()), "virginica share:", tot['virginica']/sum(tot.values()))
print("pairs:", dict(pairs))
# purity consistency check on seed 0 and inspect the single setosa mismatch (seed 4)
W0, _ = som_lab.train_som(Xz, seed=0)
r0 = som_lab.evaluate(Xz, W0, y, 8, 5)
print("seed0 purity from evaluate:", r0['purity'], "1-5/150 =", 1-5/150)
W4, _ = som_lab.train_som(Xz, seed=4)
d2 = som_lab.distances(Xz, W4)
bmu = np.argmin(d2, axis=1)
set_idx = np.where(y == 'setosa')[0]
for node in np.unique(bmu[set_idx]):
    idx = bmu == node
    u, c = np.unique(y[idx], return_counts=True)
    maj = u[np.argmax(c)]
    for i in np.where((bmu == node) & (y != maj))[0]:
        srt = np.argsort(d2[i])
        print("seed4 setosa sample", i, "node", node, "maj", maj, "d1,d2 =", d2[i][srt[0]], d2[i][srt[1]], "nodes", srt[0], srt[1])