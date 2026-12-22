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
    # P: (n,d) hull points, Q: (m,d) query points -> (m,) distances
    Pt = P.T
    L = 2.0 * np.linalg.norm(Pt, 2)**2
    m, n = Q.shape[0], P.shape[0]
    lam = np.full((m, n), 1.0/n); z = lam.copy(); t = 1.0
    for _ in range(iters):
        g = (z @ Pt - Q) @ P
        lam_new = proj_simplex_rows(z - g / L)
        t_new = (1 + np.sqrt(1 + 4*t*t))/2
        z = lam_new + ((t-1)/t_new)*(lam_new - lam)
        lam, t = lam_new, t_new
    return np.linalg.norm(z @ Pt - Q, axis=1)

# quick consistency check vs scalar version on a small case
def dist_to_hull(P, p, iters=3000):
    d = dists_to_hull_batch(P, np.array([p]), iters)
    return d[0]
P = np.array([[0.,0.],[1.,0.],[0.,1.],[1.,1.]])
print("check inside:", dist_to_hull(P, [0.5,0.5]), "outside:", dist_to_hull(P, [2.,2.]))

X, Xz, y = som_lab.load_iris()
mask_vv = (y == 'versicolor') | (y == 'virginica')
hull_samples = Xz[mask_vv]
tol = 1e-3
rows = []
for seed in range(25):
    W, info = som_lab.train_som(Xz, seed=seed)
    d2 = som_lab.distances(Xz, W)
    bmu = d2.argmin(axis=1)
    used = np.unique(bmu)
    unused = np.setdiff1d(np.arange(40), used)
    node_sp = {}
    for k in used:
        cnt = [np.sum((bmu==k)&(y=='setosa')), np.sum((bmu==k)&(y=='versicolor')), np.sum((bmu==k)&(y=='virginica'))]
        node_sp[k] = ['setosa','versicolor','virginica'][int(np.argmax(cnt))]
    hullA = np.array([W[k] for k in used if node_sp[k] in ('versicolor','virginica')])
    allk = np.arange(40)
    dA = dists_to_hull_batch(hullA, W[allk])
    inA = dA < tol
    used_in = np.array([inA[k] for k in used]); unused_in = np.array([inA[k] for k in unused])
    dB = dists_to_hull_batch(hull_samples, W[allk])
    inB = dB < tol
    used_inB = np.array([inB[k] for k in used]); unused_inB = np.array([inB[k] for k in unused])
    rows.append((seed, len(used), len(unused), len(hullA),
                 unused_in.mean(), used_in.mean(), unused_inB.mean(), used_inB.mean(),
                 dA, dB))
    print(f"seed {seed:2d} used {len(used)} unused {len(unused)} hullA {len(hullA)} | A: unused {unused_in.mean():.2f} used {used_in.mean():.2f} | B: unused {unused_inB.mean():.2f} used {used_inB.mean():.2f}")

dA = np.array([r[4]-r[5] for r in rows]); dB = np.array([r[6]-r[7] for r in rows])
print("A diff: mean %.3f std %.3f min %.3f max %.3f | >=0.15: %d/25" % (dA.mean(), dA.std(), dA.min(), dA.max(), (dA>=0.15).sum()))
print("B diff: mean %.3f std %.3f min %.3f max %.3f | >=0.15: %d/25" % (dB.mean(), dB.std(), dB.min(), dB.max(), (dB>=0.15).sum()))
fuA = np.array([r[4] for r in rows]); fuB = np.array([r[6] for r in rows])
usA = np.array([r[5] for r in rows]); usB = np.array([r[7] for r in rows])
print("mean unused inside: A %.3f B %.3f | mean used inside: A %.3f B %.3f" % (fuA.mean(), fuB.mean(), usA.mean(), usB.mean()))
print("fuA>0.5 & usedA<0.35:", int(((fuA>0.5)&(usA<0.35)).sum()), "| fuB>0.5 & usedB<0.35:", int(((fuB>0.5)&(usB<0.35)).sum()))
# tolerance sensitivity for reading A: distances distribution near tol
alld = np.concatenate([r[8] for r in rows])
print("A distances: frac < 1e-5:", (alld<1e-5).mean(), " frac in [1e-5,1e-3):", ((alld>=1e-5)&(alld<1e-3)).mean(), " frac >=1e-3:", (alld>=1e-3).mean())
print("A smallest nonzero distances:", np.sort(alld[alld>=1e-5])[:5])