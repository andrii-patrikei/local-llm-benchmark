import numpy as np, som_lab

X, Xz, y = som_lab.load_iris()
W, info = som_lab.train_som(Xz, seed=42)
ev = som_lab.evaluate(Xz, W, y, 8, 5)
print("baseline:", {k: ev[k] for k in ['qe','te','nodes_used','purity']})

def proj_simplex(v):
    u = np.sort(v)[::-1]
    css = np.cumsum(u) - 1.0
    ind = np.arange(len(v))
    cond = u - css / (ind + 1) > 0
    rho = ind[cond][-1]
    theta = css[cond][-1] / (rho + 1)
    return np.maximum(v - theta, 0.0)

def dist_to_hull(P, p, iters=20000):
    # min ||P@lam - p||^2 s.t. lam in simplex, via FISTA
    n = P.shape[0]
    L = 2.0 * np.linalg.norm(P, 2)**2
    lam = np.full(n, 1.0 / n); z = lam.copy(); t = 1.0
    Pt = P.T
    for _ in range(iters):
        g = Pt @ (P @ z - p)
        lam_new = proj_simplex(z - g / L)
        t_new = (1 + np.sqrt(1 + 4 * t * t)) / 2
        z = lam_new + ((t - 1) / t_new) * (lam_new - lam)
        lam, t = lam_new, t_new
    return float(np.linalg.norm(P @ lam - p))

# hand-made tests (2D)
P = np.array([[0.,0.],[1.,0.],[0.,1.],[1.,1.]])
print("inside center:", dist_to_hull(P, [0.5,0.5], 20000))
print("inside near edge:", dist_to_hull(P, [0.9,0.1], 20000))
print("outside:", dist_to_hull(P, [2.,2.], 20000))
print("outside slightly:", dist_to_hull(P, [1.05,0.5], 20000))
# 4D: convex combination of 3 points -> inside by construction
rng = np.random.default_rng(0)
Q = rng.normal(size=(5,4))
lam = rng.dirichlet(np.ones(5))
print("4D convex combo:", dist_to_hull(Q, Q @ lam, 20000))
print("4D far point:", dist_to_hull(Q, Q @ lam + 3.0, 20000))
# convergence check: fewer iters on 4D combo
print("4D combo 2000 iters:", dist_to_hull(Q, Q @ lam, 2000))