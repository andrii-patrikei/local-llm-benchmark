import numpy as np, som_lab
X, Xz, y = som_lab.load_iris()
y = np.asarray(y)
setosa = (y == 'setosa'); Xz_vv = Xz[~setosa]

def node_stats(W):
    b = som_lab.distances(Xz, W).argmin(axis=1)
    ns = np.bincount(b[setosa], minlength=40)
    nv = np.bincount(b[~setosa], minlength=40)
    return ns, nv, (ns > 0) & (nv == 0)

# (a) loose denominator + (b) different stage-2 seed
loose_tot = loose_excl = 0
alt_kept, alt_tot = 0, 0
for s in range(10):
    W1, _ = som_lab.train_som(Xz, steps=5000, seed=s)
    ns1, nv1, excl1 = node_stats(W1)
    loose_tot += int((ns1 > 0).sum())
    loose_excl += int(excl1[np.where(ns1 > 0)[0]].sum()) if (ns1>0).any() else 0
    W2, _ = som_lab.train_som(Xz_vv, steps=500, alpha=(0.05,0.01), sigma=(1.0,0.5), seed=100+s, init=W1)
    ns2, nv2, excl2 = node_stats(W2)
    s1 = np.where(excl1)[0]
    alt_tot += len(s1); alt_kept += int(excl2[s1].sum())
print("loose reading: stage1 nodes with >=1 setosa winner = %d; of those exclusive after s2 = %d" % (loose_tot, loose_excl))
print("stage-2 seed=100+s: kept %d/%d = %.3f" % (alt_kept, alt_tot, alt_kept/alt_tot))

# (c) early deprivation at 5000 steps
excl5, has5 = [], []
for s in range(10):
    W0, _ = som_lab.train_som(Xz_vv, steps=5000, seed=s)
    ns0, nv0, excl0 = node_stats(W0)
    excl5.append(int(excl0.sum())); has5.append(int((ns0>0).sum()))
print("early 5000 steps: exclusive per seed:", excl5, " has-setosa-winner per seed:", has5)