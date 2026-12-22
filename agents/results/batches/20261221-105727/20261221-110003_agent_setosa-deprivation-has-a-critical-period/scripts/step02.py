import numpy as np, som_lab
X, Xz, y = som_lab.load_iris()
y = np.asarray(y)
setosa = (y == 'setosa')
vv = ~setosa
Xz_vv = Xz[vv]

def node_stats(W):
    b = som_lab.distances(Xz, W).argmin(axis=1)
    ns = np.bincount(b[setosa], minlength=40)
    nv = np.bincount(b[~setosa], minlength=40)
    has_set = ns > 0
    excl = has_set & (nv == 0)
    return ns, nv, excl

rows, cols = 8, 5
pool_s1_excl, pool_kept = 0, 0
per_seed = []
early_excl_counts, early_has_counts = [], []
qe2, te2 = [], []

for s in range(10):
    W1, _ = som_lab.train_som(Xz, steps=5000, seed=s)
    ns1, nv1, excl1 = node_stats(W1)
    W2, _ = som_lab.train_som(Xz_vv, steps=500, alpha=(0.05,0.01), sigma=(1.0,0.5), seed=s, init=W1)
    ns2, nv2, excl2 = node_stats(W2)
    s1_nodes = np.where(excl1)[0]
    kept = int(excl2[s1_nodes].sum()) if len(s1_nodes) else 0
    frac = kept/len(s1_nodes) if len(s1_nodes) else float('nan')
    per_seed.append((s, len(s1_nodes), kept, round(frac,3),
                     int(excl1.sum()), int(excl2.sum()), int(ns2[setosa].sum())))
    pool_s1_excl += len(s1_nodes); pool_kept += kept
    ev2 = som_lab.evaluate(Xz_vv, W2, y, rows, cols)  # note: evaluate on all flowers
    ev2 = som_lab.evaluate(Xz, W2, y, rows, cols)
    qe2.append(ev2['qe']); te2.append(ev2['te'])

    W0, _ = som_lab.train_som(Xz_vv, steps=5500, seed=s)
    ns0, nv0, excl0 = node_stats(W0)
    early_excl_counts.append(int(excl0.sum()))
    early_has_counts.append(int((ns0>0).sum()))

print("seed | s1_excl_nodes | kept | frac | excl1 | excl2 | setosa_winners_stage2")
for r in per_seed: print(r)
print("pooled: %d/%d = %.3f" % (pool_kept, pool_s1_excl, pool_kept/max(pool_s1_excl,1)))
fr = [r[3] for r in per_seed if not np.isnan(r[3])]
print("per-seed frac mean %.3f min %.3f, seeds >=0.8: %d/10" % (np.mean(fr), np.min(fr), sum(f>=0.8 for f in fr)))
print("early deprivation setosa-exclusive nodes per seed:", early_excl_counts)
print("early deprivation nodes with >=1 setosa winner per seed:", early_has_counts)
print("stage2 QE mean %.4f, TE mean %.4f (all flowers)" % (np.mean(qe2), np.mean(te2)))