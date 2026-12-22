import som_lab, numpy as np
X, Xz, y = som_lab.load_iris()
species = ['setosa','versicolor','virginica']
idx = {s: np.where(y==s)[0] for s in species}
cent = {s: Xz[idx[s]].mean(axis=0) for s in species}

def mismatch_info(W):
    b = som_lab.node_species(Xz, W, y)
    maj = np.empty(len(b), dtype='<U10')
    for k in np.unique(b):
        c,_ = np.unique(y[b==k], return_counts=True)
        maj[b==k] = y[b==k][np.argmax(c)]
    return b, (maj != y)

seeds = list(range(20))
rows = []   # per-seed: species -> (n_mis, mean dist mis, mean dist cor)
tot = {s: {'mis':[], 'cor':[]} for s in species}
f3 = {s: {'mis':[], 'cor':[]} for s in species}
for sd in seeds:
    W,_ = som_lab.train_som(Xz, seed=sd)
    b, mis = mismatch_info(W)
    eu = np.sqrt(((Xz - cent[y])**2).sum(axis=1))
    for s in species:
        m = idx[s]
        tot[s]['mis'].append(dict(zip(range(len(m)), [(mis[m][i], eu[m][i], Xz[m][i,2]) for i in range(len(m))])))
        rows.append((sd, s, mis[m].sum(), eu[m][mis[m]].mean() if mis[m].any() else np.nan,
                     eu[m][~mis[m]].mean(), Xz[m][mis[m],2].mean() if mis[m].any() else np.nan,
                     Xz[m][~mis[m],2].mean()))
    # counts
    print(sd, [int(mis[idx[s]].sum()) for s in species])