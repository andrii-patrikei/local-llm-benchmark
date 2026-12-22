import som_lab, numpy as np

X, Xz, y = som_lab.load_iris()
cols = 5
is_set = (y == "setosa")
is_vv = (y != "setosa")

def adj_mask(b1, b2, cols):
    r1, c1 = np.divmod(b1, cols); r2, c2 = np.divmod(b2, cols)
    return (np.abs(r1-r2) <= 1) & (np.abs(c1-c2) <= 1)

rows_out = []
for seed in range(20):
    W, info = som_lab.train_som(Xz, seed=seed)
    d2 = som_lab.distances(Xz, W)
    order = np.argsort(d2, axis=1)
    b1, b2 = order[:,0], order[:,1]
    err = ~adj_mask(b1, b2, cols)          # per-sample topographic error
    te_set = err[is_set].mean()            # 50 samples
    te_vv  = err[is_vv].mean()             # 100 samples
    te_all = err.mean()
    n_err = int(err.sum())
    n_err_vv = int(err[is_vv].sum())

    # majority species per used node
    assign = np.argmin(d2, axis=1)
    maj = {}
    for node in np.unique(assign):
        _, counts = np.unique(y[assign == node], return_counts=True)
        maj[node] = {s: c for s, c in zip(*np.unique(y[assign==node], return_counts=True))}
    maj_species = {k: max(v, key=v.get) for k, v in maj.items()}

    # adjacent pairs (8-neighbour) where both nodes used and majority species differ,
    # restricted to pairs whose two majority species are both in {versicolor, virginica}
    nodes = np.array(sorted(maj_species))
    pairs_vv, pairs_any, pairs_4 = [], [], []
    for i, a in enumerate(nodes):
        for b in nodes[i+1:]:
            ra, ca = divmod(a, cols); rb, cb = divmod(b, cols)
            dr, dc = abs(ra-rb), abs(ca-cb)
            if dr > 1 or dc > 1: continue
            sa, sb = maj_species[a], maj_species[b]
            if sa == sb: continue
            pairs_any.append((a, b))
            if dr == 1 and dc == 1:
                pass  # 8-adj only counted in pairs_any? keep diagonal separate
            if sa in ("versicolor","virginica") and sb in ("versicolor","virginica"):
                pairs_vv.append((a, b, sa, sb))
            if dr <= 1 and dc <= 1 and (dr+dc == 1):
                pairs_4.append((a, b))
    rows_out.append((seed, te_set, te_vv, te_all, n_err, n_err_vv,
                     len(pairs_vv), len(pairs_any)))

seeds = np.arange(20)
ts = np.array([r[1] for r in rows_out]); tv = np.array([r[2] for r in rows_out])
ta = np.array([r[3] for r in rows_out]); pv = np.array([r[6] for r in rows_out])
pa = np.array([r[7] for r in rows_out]); ne = np.array([r[5] for r in rows_out])
print("seed te_set te_vv te_all nerr_vv pairs_vv pairs_any")
for r in rows_out:
    print(f"{r[0]:3d} {r[1]:.4f} {r[2]:.4f} {r[3]:.4f} {r[5]:2d} {r[6]:2d} {r[7]:2d}")
print("mean te_set %.4f  mean te_vv %.4f  mean te_all %.4f" % (ts.mean(), tv.mean(), ta.mean()))
print("ratio mean_vv/mean_set = %.2f" % (tv.mean()/ts.mean()))
print("seeds with te_set<=0.005:", int((ts<=0.005).sum()), "/20")
print("seeds with te_vv>=0.03:", int((tv>=0.03).sum()), "/20")
print("seeds with ratio>=5:", int((tv/np.maximum(ts,1e-9)>=5).sum()), "/20 (setosa TE=0 -> inf)")
print("seeds with >=2 vv-boundary pairs:", int((pv>=2).sum()), "/20; mean pairs %.2f, max %d" % (pv.mean(), pv.max()))
print("seeds with >=2 any-majority-differing pairs:", int((pa>=2).sum()), "/20")
print("total vv errors across seeds:", int(ne.sum()), "of", int(sum(r[4] for r in rows_out)))