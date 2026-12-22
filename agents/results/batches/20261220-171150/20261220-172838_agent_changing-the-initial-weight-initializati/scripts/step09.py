import numpy as np, som_lab
from som_lab import load_iris, train_som, evaluate, distances, node_species
X, Xz, y = load_iris()
Wd, id_ = train_som(Xz, seed=0, init="data")
Wn, in_ = train_som(Xz, seed=0, init="normal")
print("W0 differ:", np.abs(id_['W0']-in_['W0']).max())
print("W max diff:", np.abs(Wd-Wn).max())
print("eval data  :", evaluate(Xz, Wd, y, 8, 5))
print("eval normal:", evaluate(Xz, Wn, y, 8, 5))
ad = node_species(Xz, Wd); an = node_species(Xz, Wn)
print("same BMU assignment:", np.array_equal(ad, an))
dd = distances(Xz, Wd); dn = distances(Xz, Wn)
print("QE data %.10f  QE normal %.10f" % (np.sqrt(dd.min(axis=1)).mean(), np.sqrt(dn.min(axis=1)).mean()))
# which nodes are BMUs in each
print("data BMU nodes:", np.unique(ad))
print("normal BMU nodes:", np.unique(an))
print("max W diff among used nodes:", max(np.abs(Wd-Wn)[np.unique(ad)].max(), np.abs(Wd-Wn)[np.unique(an)].max()))