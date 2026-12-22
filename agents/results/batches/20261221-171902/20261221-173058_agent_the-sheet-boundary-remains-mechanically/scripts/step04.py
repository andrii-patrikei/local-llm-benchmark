import numpy as np, som_lab
X, Xz, y = som_lab.load_iris()

def train_snapshot(Xz, rows=8, cols=5, steps=10000, alpha=(0.5,0.01), sigma=(3.0,0.5), seed=42, snaps=(9000,10000)):
    n = len(Xz)
    rng = np.random.default_rng(seed)
    init_rows = rng.integers(0, n, size=rows*cols)
    sample_idx = rng.integers(0, n, size=steps)
    W = Xz[init_rows].astype(float).copy()
    r = np.repeat(np.arange(rows), cols).astype(float)
    c = np.tile(np.arange(cols), rows).astype(float)
    out = {}
    for t in range(steps):
        a, s = som_lab.schedule(t, steps, alpha, sigma)
        x = Xz[sample_idx[t]]
        d2 = ((W - x)**2).sum(axis=1)
        bmu = int(np.argmin(d2))
        dr = r - bmu//cols; dc = c - bmu%cols
        h = np.exp(-(dr**2+dc**2)/(2.0*s**2))
        W += a * h[:,None] * (x - W)
        if (t+1) in snaps:
            out[t+1] = W.copy()
    return out

W42, info42 = som_lab.train_som(Xz, seed=42)
snaps = train_snapshot(Xz, seed=42)
print("array_equal vs lab:", np.array_equal(snaps[10000], W42), np.array_equal(snaps[9000], snaps[9000]))
print("max abs diff:", np.abs(snaps[10000]-W42).max())
# also check a non-42 seed against lab module
W7, _ = som_lab.train_som(Xz, seed=7)
s7 = train_snapshot(Xz, seed=7)
print("seed7 equal:", np.array_equal(s7[10000], W7))
# also sigma=(3.0,1.0) path check vs lab
W42b,_ = som_lab.train_som(Xz, seed=42, sigma=(3.0,1.0))
s42b = train_snapshot(Xz, seed=42, sigma=(3.0,1.0))
print("sigma1.0 equal:", np.array_equal(s42b[10000], W42b))