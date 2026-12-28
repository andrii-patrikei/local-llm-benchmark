import numpy as np
from som_lab import load_iris, train_many, node_species
X, Xz, y = load_iris()
Ws = train_many(Xz, list(range(200)))
mask = y != 'setosa'
W = Ws[0]
bmus = node_species(Xz, W, y)
s=set(bmus[y=='setosa']); n=set(bmus[mask])
owner_nodes = s-n
print("owner_nodes", list(owner_nodes)[:10])
print("manual", all(int(bmus[idx]) in int(o) for idx in np.where(y=='setosa')[:10] for o in owner_nodes))
print("isin list", np.isin(bmus[y=='setosa'].tolist(), list(owner_nodes)))
