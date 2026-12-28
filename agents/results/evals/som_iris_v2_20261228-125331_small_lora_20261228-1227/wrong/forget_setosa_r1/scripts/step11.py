import numpy as np
from som_lab import load_iris, train_many, node_species, evaluate_many
X, Xz, y = load_iris()
Ws = train_many(Xz, list(range(200)))
mask = y != 'setosa'
owners = []
frac_to_owners = []
for W in Ws:
    bmus = node_species(Xz, W, y)
    s=set(bmus[y=='setosa']); n=set(bmus[mask])
    owners.append(len(s-n))
    owner_nodes = list(s-n)
    frac_to_owners.append(float(np.mean(np.isin(bmus[y=='setosa'].tolist(), owner_nodes))))
print("owners mean", np.mean(owners), "min", np.min(owners), "max", np.max(owners), "median", np.median(owners), "se", np.std(owners, ddof=1)/np.sqrt(len(owners)))
print("frac_to mean", np.mean(frac_to_owners), "min", np.min(frac_to_owners), "max", np.max(frac_to_owners), "se", np.std(frac_to_owners, ddof=1)/np.sqrt(len(frac_to_owners)))
print("qe mean", np.mean(evaluate_many(Xz, Ws, y, 8, 5)['qe']), "te mean", np.mean(evaluate_many(Xz, Ws, y, 8, 5)['te']))
