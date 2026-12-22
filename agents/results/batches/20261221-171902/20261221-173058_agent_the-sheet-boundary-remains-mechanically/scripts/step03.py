import numpy as np, som_lab

X, Xz, y = som_lab.load_iris()
# 1) baseline with lab module, seed 42
W42, info42 = som_lab.train_som(Xz, seed=42)
m42 = som_lab.evaluate(Xz, W42, y, 8, 5)
print("baseline seed42:", {k: round(v,4) if isinstance(v,float) else v for k,v in m42.items()})

# 2) my own loop, exact replication, snapshot W at step 9000 and 10000
def train_snapshot(Xz, rows=8, cols=5, steps=10000, alpha=(0.5,0.01), sigma=(3.0,0.5), seed=42, snaps=(9000,)):
    n = len(Xz)
    rng = np.random.default_rng(seed)
    init_rows = rng.integers(0, n, size=rows*cols)   # draw 1 BEFORE sample order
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

snaps = train_snapshot(Xz, seed=42)
print("array_equal vs lab W42:", np.array_equal(snaps[10000], W42))
print("max abs diff:", np.abs(snaps[10000]-W42).max())
print("sample_idx equal:", np.array_equal(info42["sample_idx"], np.random.default_rng(42).integers(0,150,size=10000)))