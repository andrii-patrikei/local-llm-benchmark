import numpy as np, som_lab
from som_lab import load_iris, train_som, distances
X, Xz, y = load_iris()
Wd, _ = train_som(Xz, seed=0, init="data")
Wn, _ = train_som(Xz, seed=0, init="normal")
diff = np.abs(Wd - Wn)
dd = distances(Xz, Wd); dn = distances(Xz, Wn)
ad = np.argmin(dd, axis=1); an = np.argmin(dn, axis=1)
print("same assignment:", np.array_equal(ad, an))
used = np.unique(np.concatenate([ad, an]))
print("nodes differing:", np.where(diff.max(axis=1) > 0)[0])
print("max diff on used nodes:", diff[used].max(), " on unused nodes:", diff[~np.isin(np.arange(40), used)].max())
# BMU node weights identical?
print("max diff among BMU-node weights:", diff[ad].max())
# second-nearest ordering identical?
o2d = np.argsort(dd, axis=1)[:,1]; o2n = np.argsort(dn, axis=1)[:,1]
print("same 2nd-nearest:", np.array_equal(o2d, o2n))
print("QE data %.16f normal %.16f" % (np.sqrt(dd.min(axis=1)).mean(), np.sqrt(dn.min(axis=1)).mean()))