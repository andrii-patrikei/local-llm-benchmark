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

Wd = W0d.copy(); Wn = W0n.copy()
diffs = []
for t in range(steps):
    a, s = som_lab.schedule(t, steps, alpha, sigma)
    x = Xz[sample_idx[t]]
    for W in (Wd, Wn):
        d2 = ((W - x) ** 2).sum(axis=1)
        bmu = int(np.argmin(d2))
        dr = r - bmu // cols; dc = c - bmu % cols
        h = np.exp(-(dr**2 + dc**2) / (2.0 * s**2))
        W += a * h[:, None] * (x - W)
    if (t+1) % 500 == 0:
        diffs.append((t+1, np.abs(Wd - Wn).max()))
for t, d in diffs:
    print(f"step {t}: max|Wd-Wn| = {d:.3e}")
print("final equal:", np.array_equal(Wd, Wn))