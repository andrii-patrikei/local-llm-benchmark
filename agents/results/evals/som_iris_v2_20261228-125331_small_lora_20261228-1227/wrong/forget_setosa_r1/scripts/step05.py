import numpy as np
from som_lab import load_iris, train_many, node_species
X, Xz, y = load_iris()
Ws = train_many(Xz, list(range(200)))
mask = y != 'setosa'
for i in [0, 1, 2, 3]:
    W = Ws[i]
    bmus = node_species(Xz, W, y)
    print("seed", i, "setosa bmus", sorted(bmus[y=='setosa']), "non bmus", sorted(bmus[mask]))
    s=set(bmus[y=='setosa']); n=set(bmus[mask])
    print("s-n", s-n, "len", len(s-n), "s in n", s.issubset(n))
    print("owners len", len(s-n))
