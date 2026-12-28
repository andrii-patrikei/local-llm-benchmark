import numpy as np
from som_lab import load_iris, train_many, node_species
X, Xz, y = load_iris()
Ws = train_many(Xz, list(range(200)))
mask = y != 'setosa'
W = Ws[0]
bmus = node_species(Xz, W, y)
print("bmus dtype", bmus.dtype, "first", bmus[:3])
s=set(bmus[y=='setosa']); n=set(bmus[mask])
print("s", s, "n", n)
owner_nodes = s-n
print("owner_nodes dtype", owner_nodes.dtype, "values", list(owner_nodes)[:5])
print("np.isin dtype bmus", bmus.dtype, "owner", owner_nodes.dtype)
print("np.isin result", np.isin(bmus[y=='setosa'], owner_nodes))
print("manual loop", all(bmus[idx] in owner_nodes for idx in np.where(y=='setosa')[:10]))
