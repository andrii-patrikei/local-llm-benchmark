import som_lab, numpy as np
X, Xz, y = som_lab.load_iris()
species = ['setosa','versicolor','virginica']
idx = {s: np.where(y==s)[0] for s in species}
cent = {s: Xz[idx[s]].mean(axis=0) for s in species}
cent_arr = np.array([cent[s] for s in y])
eu = np.sqrt(((Xz - cent_arr)**2).sum(axis=1))

# pooled within-species covariance -> Mahalanobis (pooled), and per-species covariance
mus = np.array([cent[s] for s in species])
Sp = np.zeros((4,4))
for s in species: Sp += np.cov(Xz[idx[s]].T)
Sp /= 3
Sinv = np.linalg.inv(Sp)
dvec = Xz - mus[[0,1,2,0][0]]  # placeholder
mah = np.sqrt(np.einsum('ij,jk,ik->i', Xz - np.array([mus[species.index(s)] for s in y]), Sinv,
                        Xz - np.array([mus[species.index(s)] for s in y])))

def mismatch_mask(W):
    b = som_lab.node_species(Xz, W, y)
    maj = np.empty(len(b), dtype='<U10')
    for k in np.unique(b):
        c,_ = np.unique(y[b==k], return_counts=True)
        maj[b==k] = y[b==k][np.argmax(c)]
    return maj != y

mis_cnt = np.zeros((20,3), dtype=int)
per_seed = {s: [] for s in species}   # (mean eu mis, mean eu cor, mean f3 mis, mean f3 cor)
pooled = {s: {'mis_eu':[], 'cor_eu':[], 'mis_mah':[], 'cor_mah':[], 'mis_f3':[], 'cor_f3':[]} for s in species}
for i, sd in enumerate(range(20)):
    W,_ = som_lab.train_som(Xz, seed=sd)
    mis = mismatch_mask(W)
    for j, s in enumerate(species):
        m = idx[s]
        mm = mis[m]
        mis_cnt[i,j] = mm.sum()
        if mm.any() and (~mm).any():
            per_seed[s].append((eu[m][mm].mean(), eu[m][~mm].mean(), Xz[m][mm,2].mean(), Xz[m][~mm,2].mean()))
        pooled[s]['mis_eu'] += list(eu[m][mm]); pooled[s]['cor_eu'] += list(eu[m][~mm])
        pooled[s]['mis_mah'] += list(mah[m][mm]); pooled[s]['cor_mah'] += list(mah[m][~mm])
        pooled[s]['mis_f3'] += list(Xz[m][mm,2]); pooled[s]['cor_f3'] += list(Xz[m][~mm,2])
    print("seed", sd, "mismatches s/v/vi:", mis_cnt[i].tolist(), "total", mis_cnt[i].sum())

print("TOTAL mismatches over 20 seeds:", mis_cnt.sum(axis=0).tolist(), mis_cnt.sum())
for s in ['versicolor','virginica']:
    a = np.array(pooled[s]['mis_eu']); b = np.array(pooled[s]['cor_eu'])
    am = np.array(pooled[s]['mis_mah']); bm = np.array(pooled[s]['cor_mah'])
    af = np.array(pooled[s]['mis_f3']); bf = np.array(pooled[s]['cor_f3'])
    print(f"\n{s}: n_mis={len(a)} n_cor={len(b)}")
    print(f"  EU z-dist to own centroid: mis mean {a.mean():.4f} sd {a.std(ddof=1):.4f} | cor mean {b.mean():.4f} sd {b.std(ddof=1):.4f} | diff {a.mean()-b.mean():+.4f} = {(a.mean()-b.mean())/b.std(ddof=1):+.2f} cor-SD")
    print(f"  Mahalanobis(pooled):       mis mean {am.mean():.4f} | cor mean {bm.mean():.4f} | diff {am.mean()-bm.mean():+.4f} = {(am.mean()-bm.mean())/bm.std(ddof=1):+.2f} cor-SD")
    print(f"  feature3 z (petal width):  mis mean {af.mean():+.4f} sd {af.std(ddof=1):.4f} | cor mean {bf.mean():+.4f} sd {bf.std(ddof=1):.4f} | diff {af.mean()-bf.mean():+.4f}")
    ps = np.array(per_seed[s])
    d_eu = ps[:,0]-ps[:,1]; d_f3 = ps[:,2]-ps[:,3]
    print(f"  per-seed (n={len(ps)}): EU diff mean {d_eu.mean():+.4f} sd {d_eu.std(ddof=1):.4f}, positive {int((d_eu>0).sum())}/{len(ps)}")
    print(f"                       f3 diff mean {d_f3.mean():+.4f} sd {d_f3.std(ddof=1):.4f}, positive {int((d_f3>0).sum())}/{len(ps)}")