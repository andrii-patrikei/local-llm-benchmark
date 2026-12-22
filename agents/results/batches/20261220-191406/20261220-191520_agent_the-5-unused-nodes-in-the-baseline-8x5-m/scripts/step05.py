import numpy as np, time

def proj_simplex_rows(V):
    m, n = V.shape
    U = np.sort(V, axis=1)[:, ::-1]
    css = np.cumsum(U, axis=1) - 1.0
    ind = np.arange(1, n + 1)
    cond = (U - css / ind) > 0
    rho = cond.sum(axis=1)                      # number of active coords
    theta = css[np.arange(m), rho - 1] / rho
    return np.maximum(V - theta[:, None], 0.0)

def hull_dist(V, P, iters=10000):
    """Distance from each row of P (m,dim) to conv(V); V (n,dim). FISTA QP on simplex."""
    V = np.asarray(V, float); P = np.asarray(P, float)
    A = V @ V.T                 # (n,n) Gram
    B = P @ V.T                 # (m,n)
    m, n = P.shape[0], V.shape[0]
    lam = np.full((m, n), 1.0 / n)
    y = lam.copy(); t = 1.0
    L = 2.0 * np.linalg.eigvalsh(A).max()
    step = 1.0 / L
    for i in range(iters):
        g = 2.0 * (y @ A - B)
        lam_new = proj_simplex_rows(y - step * g)
        t_new = (1.0 + np.sqrt(1.0 + 4.0 * t * t)) / 2.0
        y = lam_new + ((t - 1.0) / t_new) * (lam_new - lam)
        lam, t = lam_new, t_new
    return np.linalg.norm(P - lam @ V, axis=1)

# hand-made tests
sq = np.array([[0.,0.],[1.,0.],[1.,1.],[0.,1.]])
P = np.array([[0.5,0.5],[1.5,0.5],[0.0,0.5],[-0.2,-0.2],[1.0,1.0],[0.25,0.75]])
print("square dists (expect 0,0.5,0,~0.283,0,0):", np.round(hull_dist(sq, P, iters=5000), 6))
tri = np.array([[0.,0.],[2.,0.],[0.,2.]])
P2 = np.array([[0.5,0.5],[1.0,0.5],[3.,3.],[0.6,0.6]])
print("tri dists (expect 0,0.5,~1.414,0):", np.round(hull_dist(tri, P2, iters=5000), 6))

import som_lab
X, Xz, y = som_lab.load_iris()
V = Xz[(y == 'versicolor') | (y == 'virginica')]
P = np.random.default_rng(0).normal(size=(40, 4)) * 0.5
t0 = time.time(); d = hull_dist(V, P, iters=10000); t10 = time.time() - t0
t0 = time.time(); d2 = hull_dist(V, P, iters=40000); t40 = time.time() - t0
print("10k iters:", round(t10,2), "s; 40k:", round(t40,2), "s; max |d10k-d40k|:", np.abs(d-d2).max())