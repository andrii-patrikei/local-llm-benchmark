import numpy as np
from som_lab import load_iris, train_som, evaluate, evaluate_many, node_species, distances

X, Xz, y = load_iris()
print("shape", X.shape, Xz.shape, np.unique(y, return_counts=True))
W, info = train_som(Xz, seed=42)
print("baseline", evaluate(Xz, W, y, 8, 5))

seeds = list(range(200))
Ws = train_many(Xz, seeds)  # defaults 8x5, 10000 steps
print("Ws shape", Ws.shape)

# non-setosa mask
mask = y != 'setosa'
print("non-setosa count", mask.sum(), "setosa count", (1-mask).sum())

owners = []
for W in Ws:
    bmus = node_species(Xz, W, y)
    setos = np.where(y == 'setosa')[0]
    non = np.where(mask)[0]
    s_bmu = set(bmus[setos])
    n_bmu = set(bmus[non])
    is_owner = s_bmu - n_bmu
    owners.append(int(np.sum(is_owner)))
print("owners per seed first 20:", owners[:20])
print("mean owners", np.mean(owners), "min", np.min(owners), "max", np.max(owners), "median", np.median(owners))
print("share >=0.75", np.mean(np.array(owners)/40 >= 0.75), "count", np.sum(np.array(owners)/40 >= 0.75))

# also fraction of setosa samples assigned to owner nodes
frac_setosa_to_owners = []
for W in Ws:
    bmus = node_species(Xz, W, y)
    setos = np.where(y == 'setosa')[0]
    owner_mask = np.zeros(len(setos), dtype=bool)
    for idx in setos:
        owner_mask |= bmus[idx] in owners[seeds.index(seed)]  # placeholder... redo loop
    # redo properly per W
    pass
# redo cleanly
for W in Ws:
    bmus = node_species(Xz, W, y)
    setos = np.where(y == 'setosa')[0]
    owner_mask = np.zeros(len(setos), dtype=bool)
    for idx in setos:
        owner_mask |= bmus[idx] in set(bmus[non])
    # wait logic wrong. Recompute:
    s_bmu = set(bmus[setos])
    n_bmu = set(bmus[non])
    owner_nodes = s_bmu - n_bmu
    owner_mask = np.isin(bmus[setos], owner_nodes)
    frac_setosa_to_owners.append(float(np.mean(owner_mask)))
print("frac setosa to owners mean", np.mean(frac_setosa_to_owners), "min", np.min(frac_setosa_to_owners), "max", np.max(frac_setosa_to_owners))
