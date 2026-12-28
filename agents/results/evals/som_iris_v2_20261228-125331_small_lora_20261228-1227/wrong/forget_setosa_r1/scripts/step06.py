import numpy as np
from som_lab import load_iris, train_many, node_species
X, Xz, y = load_iris()
Ws = train_many(Xz, list(range(200)))
mask = y != 'setosa'
for i in [0]:
    W = Ws[i]
    bmus = node_species(Xz, W, y)
    s=set(bmus[y=='setosa']); n=set(bmus[mask])
    owner_nodes = s-n
    print("owner_nodes", sorted(owner_nodes))
    print("isins", np.isin(bmus[y=='setosa'], owner_nodes)[:10], "mean", np.mean(np.isin(bmus[y=='setosa'], owner_nodes)))
    print("setosa bmus", sorted(bmus[y=='setosa']))
    print("non bmus min", min(bmus[mask]), "max", max(bmus[mask]))
