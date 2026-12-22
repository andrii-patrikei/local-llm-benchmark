import som_lab, numpy as np
from collections import Counter
X, Xz, y = som_lab.load_iris()
sp = sorted(set(y))
rows_per_seed = []
tot_mismatch = Counter(); tot_pairs = Counter()
seed_all_confined = 0; seed_virg_half = 0; seed_no_mismatch = 0
for seed in range(20):
    W, info = som_lab.train_som(Xz, seed=seed)
    res = som_lab.evaluate(Xz, W, y, 8, 5)
    d2 = som_lab.distances(Xz, W)
    bmu = np.argmin(d2, axis=1)
    mism = Counter()          # mismatch count per true species
    pairs = Counter()         # (true species -> node majority) pairs
    for node in np.unique(bmu):
        idx = bmu == node
        _, counts = np.unique(y[idx], return_counts=True)
        maj = sp[int(np.argmax(np.unique(y[idx], return_counts=True)[0] == 0))] if False else None
        u, c = np.unique(y[idx], return_counts=True)
        maj = u[np.argmax(c)]
        bad = idx & (y != maj)
        for s in y[bad]:
            mism[s] += 1; pairs[(s, maj)] += 1
    n_mis = sum(mism.values())
    tot_mismatch.update(mism); tot_pairs.update(pairs)
    if mism['setosa'] == 0: seed_all_confined += 1
    if n_mis == 0: seed_no_mismatch += 1
    if n_mis > 0 and mism['virginica'] * 2 >= n_mis: seed_virg_half += 1
    rows_per_seed.append((seed, res['qe'], res['te'], n_mis, mism['setosa'], mism['versicolor'], mism['virginica']))
print("seed  QE      TE      n_mis seto vers virg")
for r in rows_per_seed:
    print(f"{r[0]:3d}  {r[1]:.4f} {r[2]:.4f}  {r[3]:3d}  {r[4]:4d} {r[5]:4d} {r[6]:4d}")
print("seeds with no setosa mismatch:", seed_all_confined, "/20")
print("seeds with zero mismatches:", seed_no_mismatch)
print("seeds with >=half virginica mismatches (of seeds with mismatches):", seed_virg_half)
print("total mismatches by species:", dict(tot_mismatch), "sum:", sum(tot_mismatch.values()))
print("setosa share overall:", tot_mismatch['setosa']/sum(tot_mismatch.values()))
print("virginica share overall:", tot_mismatch['virginica']/sum(tot_mismatch.values()))
print("mismatch pairs (true->maj):", dict(tot_pairs))