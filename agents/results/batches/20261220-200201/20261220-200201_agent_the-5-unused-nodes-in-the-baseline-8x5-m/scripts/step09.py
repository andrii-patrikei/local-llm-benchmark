import numpy as np, som_lab

def proj_simplex_rows(V):
    m, n = V.shape
    U = np.sort(V, axis=1)[:, ::-1]
    css = np.cumsum(U, axis=1) - 1.0
    ind = np.arange(n)
    cond = U - css / (ind + 1) > 0
    rho = np.where(cond, ind, -1).max(axis=1)
    theta = css[np.arange(m), rho] / (rho + 1)
    return np.maximum(V - theta[:, None], 0.0)

def dists_to_hull_batch(P, Q, iters=3000):
    Pt = P.T
    L = 2.0 * np.linalg.norm(Pt, 2)**2
    m, n = Q.shape[0], P.shape[0]
    lam = np.full((m, n), 1.0/n); z = lam.copy(); t = 1.0
    for _ in range(iters):
        g = (z @ P - Q) @ P.T
        lam_new = proj_simplex_rows(z - g / L)
        t_new = (1 + np.sqrt(1 + 4*t*t))/2
        z = lam_new + ((t-1)/t_new)*(lam_new - lam)
        lam, t = lam_new, t_new
    return np.linalg.norm(z @ P - Q, axis=1)

X, Xz, y = som_lab.load_iris()
mask_vv = (y == 'versicolor') | (y == 'virginica')
mask_set = (y == 'setosa')
hull_vv = Xz[mask_vv]; hull_set = Xz[mask_set]

# seed 42 detail
W, info = som_lab.train_som(Xz, seed=42)
d2 = som_lab.distances(Xz, W); bmu = d2.argmin(axis=1)
used = np.unique(bmu); unused = np.setdiff1d(np.arange(40), used)
dA = dists_to_hull_batch(hull_vv, W); dS = dists_to_hull_batch(hull_set, W)
print("seed42 unused nodes:", unused)
print("seed42 unused inside vv-sample-hull:", [bool(dA[k]<1e-3) for k in unused])
print("seed42 unused inside setosa-sample-hull:", [bool(dS[k]<1e-3) for k in unused])
print("seed42 used inside vv hull frac:", (dA[used]<1e-3).mean(), " unused:", (dA[unused]<1e-3).mean())

# tolerance robustness over seeds 0-24, reading B (sample hulls)
for tol in [1e-5, 1e-3, 1e-2, 5e-2]:
    diffs = []; fu = []; us = []
    for seed in range(25):
        W, _ = som_lab.train_som(Xz, seed=seed)
        d2 = som_lab.distances(Xz, W); bmu = d2.argmin(axis=1)
        used = np.unique(bmu); unused = np.setdiff1d(np.arange(40), used)
        dB = dists_to_hull_batch(hull_vv, W)
        u_in = (dB[unused]<tol).mean(); us_in = (dB[used]<tol).mean()
        diffs.append(u_in-us_in); fu.append(u_in); us.append(us_in)
    diffs = np.array(diffs)
    print(f"tol={tol:g}: mean diff {diffs.mean():+.3f} (std {diffs.std():.3f}), >=0.15: {(diffs>=0.15).sum()}/25, mean unused-in {np.mean(fu):.3f} used-in {np.mean(us):.3f}")

# where are unused nodes: setosa hull fraction across seeds
fu_set = []; us_set = []
for seed in range(25):
    W, _ = som_lab.train_som(Xz, seed=seed)
    d2 = som_lab.distances(Xz, W); bmu = d2.argmin(axis=1)
    used = np.unique(bmu); unused = np.setdiff1d(np.arange(40), used)
    dS = dists_to_hull_batch(hull_set, W)
    fu_set.append((dS[unused]<1e-3).mean()); us_set.append((dS[used]<1e-3).mean())
print("setosa hull: mean unused-in %.3f used-in %.3f" % (np.mean(fu_set), np.mean(us_set)))