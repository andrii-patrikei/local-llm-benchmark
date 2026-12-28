import numpy as np
from som_lab import load_iris, train_som, evaluate, train_many, node_species, evaluate_many
X, Xz, y = load_iris()
Ws = train_many(Xz, list(range(200)))
mask = y != 'setosa'
owners = []
frac_to_owners = []
for W in Ws:
    bmus = node_species(Xz, W, y)
    s_bmu = set(bmus[y=='setosa'])
    n_bmu = set(bmus[mask])
    is_owner = s_bmu - n_bmu
    owners.append(len(is_owner))
    owner_nodes = s_bmu - n_bmu
    frac_to_owners.append(float(np.mean(np.isin(bmus[y=='setosa'], owner_nodes))))
print("n", len(Ws))
print("owners mean", np.mean(owners), "min", np.min(owners), "max", np.max(owners), "median", np.median(owners), "se", np.std(owners, ddof=1)/np.sqrt(len(owners)))
print("share owners >=0.75", np.mean(np.array(owners)/40 >= 0.75), "count", np.sum(np.array(owners)/40 >= 0.75), "mean share", np.mean(np.array(owners)/40))
print("frac setosa to owners mean", np.mean(frac_to_owners), "min", np.min(frac_to_owners), "max", np.max(frac_to_owners), "se", np.std(frac_to_owners, ddof=1)/np.sqrt(len(frac_to_owners)))
print("qe mean", np.mean(evaluate_many(Xz, Ws, y, 8, 5)['qe']), "te mean", np.mean(evaluate_many(Xz, Ws, y, 8, 5)['te']))
