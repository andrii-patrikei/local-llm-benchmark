import som_lab, numpy as np

X, Xz, y = som_lab.load_iris()
n, steps, rows, cols = len(Xz), 10000, 8, 5
alpha, sigma = (0.5, 0.01), (3.0, 0.5)

def run(W0, sample_idx):
    W = W0.copy()
    r = np.repeat(np.arange(rows), cols).astype(float)
    c = np.tile(np.arange(cols), rows).astype(float)
    for t in range(steps):
        a, s = som_lab.schedule(t, steps, alpha, sigma)
        x = Xz[sample_idx[t]]
        d2 = ((W - x) ** 2).sum(axis=1)
        bmu = int(np.argmin(d2))
        dr = r - bmu // cols; dc = c - bmu % cols
        h = np.exp(-(dr**2 + dc**2) / (2.0 * s**2))
        W += a * h[:, None] * (x - W)
    return W

seed = 42
rng = np.random.default_rng(seed)
init_rows = rng.integers(0, n, size=rows*cols)
sample_idx = rng.integers(0, n, size=steps)
W0d = Xz[init_rows].astype(float)
W0n = som_lab.initial_weights(Xz, rows, cols, "normal", seed, 0.05)

# verify replica matches train_som
Wr, _ = som_lab.train_som(Xz, init="data", seed=42)
Wrep = run(W0d, sample_idx)
print("replica == train_som:", np.array_equal(Wr, Wrep))

Wdn = run(W0d, sample_idx)   # placeholder
# trace difference: run both loops simultaneously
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
    if (t+1) % 250 == 0:
        diffs.append((t+1, np.abs(Wd - Wn).max()))
for t, d in diffs[::4]:
    print(f"step {t}: max|Wd-Wn| = {d:.3e}")
print("final equal:", np.array_equal(Wd, Wn), "final diff:", np.abs(Wd-Wn).max())