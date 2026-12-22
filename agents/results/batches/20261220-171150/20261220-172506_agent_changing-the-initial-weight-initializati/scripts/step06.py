import som_lab, numpy as np

X, Xz, y = som_lab.load_iris()
n, steps, rows, cols = len(Xz), 10000, 8, 5
alpha, sigma = (0.5, 0.01), (3.0, 0.5)
r = np.repeat(np.arange(rows), cols).astype(float)
c = np.tile(np.arange(cols), rows).astype(float)

seed = 42
rng = np.random.default_rng(seed)
init_rows = rng.integers(0, n, size=rows*cols)
sample_idx = rng.integers(0, n, size=steps)
W0d = Xz[init_rows].astype(float)
W0n = som_lab.initial_weights(Xz, rows, cols, "normal", seed, 0.05)
print("W0d[0]:", np.round(W0d[0],3), "W0n[0]:", np.round(W0n[0],3))

Wd = W0d.copy(); Wn = W0n.copy()
first_eq = None
for t in range(200):
    a, s = som_lab.schedule(t, steps, alpha, sigma)
    x = Xz[sample_idx[t]]
    for W in (Wd, Wn):
        d2 = ((W - x) ** 2).sum(axis=1)
        bmu = int(np.argmin(d2))
        dr = r - bmu // cols; dc = c - bmu % cols
        h = np.exp(-(dr**2 + dc**2) / (2.0 * s**2))
        W += a * h[:, None] * (x - W)
    d = np.abs(Wd - Wn).max()
    if t < 30 or d == 0.0 and first_eq is None:
        print(f"step {t+1}: a={a:.4f} s={s:.3f} max|dW|={d:.3e}")
    if d == 0.0 and first_eq is None:
        first_eq = t + 1
        break
print("first step with identical weights:", first_eq)