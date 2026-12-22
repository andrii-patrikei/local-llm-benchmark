import numpy as np, time

def proj_simplex_rows(V):
    m, n = V.shape
    U = np.sort(V, axis=1)[:, ::-1]
    css = np.cumsum(U, axis=1) - 1.0
    ind = np.arange(1, n + 1)
    cond = (U - css / ind) > 0
    rho = (cond * ind).sum(axis=1)
    theta = css[np.arange(m), rho - 1] / rho
    return np.maximum(V - theta[:, None], 0.0)

def hull_dist(V, P, iters=10000):
    """Distance from each row of P to conv(V) via FISTA on the simplex QP."""
    Q = V.T @ V
    C = V.T @ P                      # (m,4)
    m, n = P.shape[0], V.shape[0]
    lam = np.full((m, n), 1.0 / n)
    y = lam.copy(); t = 1.0
    L = 2.0 * np.linalg.eigvalsh(Q).max()
    step = 1.0 / L
    for i in range(iters):
        g = 2.0 * (y @ Q - C)
        lam_new = proj_simplex_rows(y - step * g)
        t_new = (1.0 + np.sqrt(1.0 + 4.0 * t * t)) / 2.0
        y = lam_new + ((t - 1.0) / t_new) * (lam_new - lam)
        lam, t = lam_new, t_new
    return np.linalg.norm(P - lam @ V, axis=1)

# hand-made test: unit square hull in 2D
sq = np.array([[0.,0.],[1.,0.],[1.,1.],[0.,1.]])
P = np.array([[0.5,0.5],[1.5,0.5],[0.0,0.5],[-0.2,-0.2],[1.0,1.0],[0.25,0.75]])
d = hull_dist(sq, P, iters=5000)
print("square hull dists:", np.round(d, 8))   # expect 0,1.5? no: (1.5,.5)->1.0? dist to hull =0.5? hull is [0,1]^2 -> dist(1.5,.5)=0.5
# triangle test
tri = np.array([[0.,0.],[2.,0.],[0.,2.]])
P2 = np.array([[0.5,0.5],[1.0,0.5],[3.,3.],[0.6,0.6]])
print("tri hull dists:", np.round(hull_dist(tri, P2, iters=5000), 8))

# timing on real data scale
import som_lab
X, Xz, y = som_lab.load_iris()
V = Xz[(y == 'versicolor') | (y == 'virginica')]
P = np.random.default_rng(0).normal(size=(40, 4)) * 0.5
t0 = time.time()
d = hull_dist(V, P, iters=10000)
print("10k iters, 100 verts x 40 pts:", round(time.time() - t0, 2), "s; max dist", d.max())
t0 = time.time()
d2 = hull_dist(V, P, iters=40000)
print("40k iters:", round(time.time() - t0, 2), "s; max diff vs 10k:", np.abs(d - d2).max())