import som_lab, numpy as np
X, Xz, y = som_lab.load_iris()
species = ['setosa','versicolor','virginica']
idx = {s: np.where(y==s)[0] for s in species}

def mismatch_mask(W):
    b = som_lab.node_species(Xz, W, y)
    maj = np.empty(len(b), dtype='<U10')
    for k in np.unique(b):
        c,_ = np.unique(y[b==k], return_counts=True)
        maj[b==k] = y[b==k][np.argmax(c)]
    return maj != y

# distance definitions (per sample, to same-species centroid)
cent_z = {s: Xz[idx[s]].mean(0) for s in species}
dz = np.sqrt(((Xz - np.array([cent_z[s] for s in y]))**2).sum(1))
cent_r = {s: X[idx[s]].mean(0) for s in species}
dr = np.sqrt(((X - np.array([cent_r[s] for s in y]))**2).sum(1))
Sp = sum(np.cov(Xz[idx[s]].T) for s in species)/3
Sinv = np.linalg.inv(Sp)
dv = Xz - np.array([cent_z[s] for s in y]); mahp = np.sqrt(np.einsum('ij,jk,ik->i', dv, Sinv, dv))
mahn = {}
for s in species:
    Si = np.linalg.inv(np.cov(Xz[idx[s]].T)); d = Xz[idx[s]]-cent_z[s]
    mahn[s] = np.sqrt(np.einsum('ij,jk,ik->i', d, Si, d))
mah_own = np.concatenate([mahn[s] for s in species])
# also feature-3-only distance and "extremeness" = |z3| relative to species
f3 = np.abs(Xz[:,2])

metrics = {'EU_z': dz, 'EU_raw': dr, 'Maha_pool': mahp, 'Maha_ownspec': mah_own, '|f3|': f3}

res = {m: {s: {'mis':[], 'cor':[]} for s in ['versicolor','virginica']} for m in metrics}
per_seed = {m: {s: [] for s in ['versicolor','virginica']} for m in metrics}
for sd in range(20):
    W,_ = som_lab.train_som(Xz, seed=sd)
    mis = mismatch_mask(W)
    for s in ['versicolor','virginica']:
        m = idx[s]; mm = mis[m]
        for name, arr in metrics.items():
            res[name][s]['mis'] += list(arr[m][mm]); res[name][s]['cor'] += list(arr[m][~mm])
            per_seed[name][s].append((arr[m][mm].mean(), arr[m][~mm].mean(), arr[m][~mm].std(ddof=1)))

print("pooled (20 seeds) diff in units of correct-sample SD, and bootstrap 95% CI of diff")
rng = np.random.default_rng(0)
for name in metrics:
    for s in ['versicolor','virginica']:
        a = np.array(res[name][s]['mis']); b = np.array(res[name][s]['cor'])
        bs = np.array([rng.choice(a,len(a)).mean()-rng.choice(b,len(b)).mean() for _ in range(2000)])
        d = a.mean()-b.mean()
        print(f"  {name:11s} {s:10s} n_mis={len(a):3d} n_cor={len(b):4d} mis={a.mean():.4f} cor={b.mean():.4f} "
              f"diff={d:+.4f} ({d/b.std(ddof=1):+.2f} corSD) CI[{np.percentile(bs,2.5):+.3f},{np.percentile(bs,97.5):+.3f}]")
print("\nper-seed: seeds with diff >= +0.4 * (that seed's cor SD), and seeds with diff>0")
for name in metrics:
    for s in ['versicolor','virginica']:
        ps = np.array(per_seed[name][s]); d = ps[:,0]-ps[:,1]; thr = 0.4*ps[:,2]
        print(f"  {name:11s} {s:10s} mean diff {d.mean():+.4f} sd {d.std(ddof=1):.4f} | >0: {int((d>0).sum())}/{len(d)} | >=0.4SD: {int((d>=thr).sum())}/{len(d)}")