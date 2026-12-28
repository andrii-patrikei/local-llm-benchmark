import numpy as np
from som_lab import load_iris, train_many, node_species
X, Xz, y = load_iris()
Ws = train_many(Xz, list(range(200)))
mask = y != 'setosa'
W = Ws[0]
bmus = node_species(Xz, W, y)
owner = set(bmus[y=='setosa']) - set(bmus[mask])
print("owner", sorted(owner))
print("setosa bmus include owner", all(int(b) in owner for b in sorted(bmus[y=='setosa'])))
print("isin", np.isin(bmus[y=='setosa'].tolist(), sorted(owner)))
