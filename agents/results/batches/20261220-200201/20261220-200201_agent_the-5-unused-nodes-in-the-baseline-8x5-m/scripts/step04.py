import numpy as np, som_lab

def proj_simplex(v):
    u = np.sort(v)[::-1]
    css = np.cumsum(u) - 1.0
    ind = np.arange(len(v))
    cond = u - css / (ind + 1) > 0
    rho = ind[cond][-1]
    theta = css[cond][-1] / (rho + 1)
    return np.maximum(v - theta, 0.0)

def dist_to_hull(P, p, iters=5000):
    n = P.shape[0]; Pt = P.T
    L = 2.0 * np.linalg.norm(Pt, 2)**2
    lam = np.full(n, 1.0/n); z = lam.copy(); t = 1.0
    for _ in range(iters):
        g = P @ (Pt @ z - p)
        lam_new = proj_simplex(z - g/L)
        t_new = (1 + np.sqrt(1 + 4*t*t))/2
        z = lam_new + ((t-1)/t_new)*(lam_new - lam)
        lam, t = lam_new, t_new
    return float(np.linalg.norm(Pt @ lam - p))

X, Xz, y = som_lab.load_iris()
tol = 1e-4
mask_vv = (y == 'versicolor') | (y == 'virginica')
hull_samples = Xz[mask_vv]  # reading B: hull of sample vectors

diffsA, diffsB = [], []
rows = []
for seed in range(25):
    W, info = som_lab.train_som(Xz, seed=seed)
    d2 = som_lab.distances(Xz, W)
    bmu = d2.argmin(axis=1)
    used = np.unique(bmu)
    unused = np.setdiff1d(np.arange(40), used)
    # species assigned to each used node
    node_sp = {}
    for k in used:
        sp = y[bmu == k]
        node_sp[k] = np.unique(sp, return_counts=True)[0][-1] if len(np.unique(sp))==1 else sp[np.argsort(-np.bincount(sp, minlength=3))]
    # simpler: majority species per node
    for k in used:
        cnt = [np.sum((bmu==k)&(y=='setosa')), np.sum((bmu==k)&(y=='versicolor')), np.sum((bmu==k)&(y=='virginica'))]
        node_sp[k] = ['setosa','versicolor','virginica'][int(np.argmax(cnt))]
    hullA_pts = np.array([W[k] for k in used if node_sp[k] in ('versicolor','virginica')])
    inA = np.array([dist_to_hull(hullA_pts, W[k], 5000) < tol for k in used])
    outA = np.array([dist_to_hull(hullA_pts, W[k], 5000) < tol for k in unused]) if len(unused) else np.array([])
    inB = np.array([dist_to_hull(hull_samples, W[k], 5000) < tol for k in used])
    outB = np.array([dist_to_hull(hull_samples, W[k], 5000) < tol for k in unused]) if len(unused) else np.array([])
    fA_u = outA.mean() if len(unused) else np.nan
    fA_used = inA.mean()
    fB_u = outB.mean() if len(unused) else np.nan
    fB_used = inB.mean()
    diffsA.append(fA_u - fA_used); diffsB.append(fB_u - fB_used)
    rows.append((seed, len(used), len(unused), len(hullA_pts), fA_u, fA_used, fB_u, fB_used))

print("seed used unused hullA_n  fuA_used  fuB")
for r in rows:
    print(f"{r[0]:2d} {r[1]:2d} {r[2]:2d} {r[3]:2d}  {r[4]:.2f} {r[5]:.2f}  {r[6]:.2f} {r[7]:.2f}")
dA = np.array(diffsA); dB = np.array(diffsB)
print("Reading A (hull of vv node weights):")
print("  diff mean %.3f  std %.3f  min %.3f  max %.3f" % (dA.mean(), dA.std(), dA.min(), dA.max()))
print("  seeds with diff>=0.15:", int((dA>=0.15).sum()), "of 25")
print("Reading B (hull of vv sample vectors):")
print("  diff mean %.3f  std %.3f  min %.3f  max %.3f" % (dB.mean(), dB.std(), dB.min(), dB.max()))
print("  seeds with diff>=0.15:", int((dB>=0.15).sum()), "of 25")
fuA = np.array([r[4] for r in rows]); fuB = np.array([r[6] for r in rows])
usA = np.array([r[5] for r in rows]); usB = np.array([r[7] for r in rows])
print("mean frac unused inside: A %.3f  B %.3f | mean frac used inside: A %.3f  B %.3f" % (fuA.mean(), fuB.mean(), usA.mean(), usB.mean()))
print("seeds with fuA>0.5 and fu_used<0.35 (A):", int(((fuA>0.5)&(usA<0.35)).sum()))
print("seeds with fuB>0.5 and fu_used<0.35 (B):", int(((fuB>0.5)&(usB<0.35)).sum()))