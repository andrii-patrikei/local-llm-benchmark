import numpy as np, som_lab

X, Xz, y = som_lab.load_iris()
print("species:", np.unique(y, return_counts=True))

m = som_lab.evaluate(Xz, som_lab.train_som(Xz, seed=42)[0], y, 8, 5)
print("baseline seed42:", {k: round(v,4) if isinstance(v,float) else v for k,v in m.items()})

# my own loop, replicating som_lab.train_som exactly
def my_train(Xz, rows=8, cols=5, steps=10000, alpha=(0.5,0.01), sigma=(3.0,0.5), seed=42,
             keep=None, const=None):
    """keep: boolean mask over samples (True = shown). const: (alpha,sigma) fixed values."""
    n = len(Xz)
    rng = np.random.default_rng(seed)
    init_rows = rng.integers(0, n, size=rows*cols)
    sample_idx = rng.integers(0, n, size=steps)
    W = Xz[init_rows].astype(float)
    r = np.repeat(np.arange(rows), cols).astype(float)
    c = np.tile(np.arange(cols), rows).astype(float)
    shown = np.ones(n, dtype=bool) if keep is None else keep
    t = 0
    while t < steps:
        i = sample_idx[t]
        if shown[i]:
            if const is None:
                a, s = som_lab.schedule(t, steps, alpha, sigma)
            else:
                a, s = const
            x = Xz[i]
            d2 = ((W - x)**2).sum(axis=1)
            bmu = int(np.argmin(d2))
            dr = r - bmu // cols; dc = c - bmu % cols
            h = np.exp(-(dr**2 + dc**2) / (2.0*s**2))
            W += a * h[:,None] * (x - W)
        t += 1
    return W

for seed in (42, 0, 7):
    W_ref = som_lab.train_som(Xz, seed=seed)[0]
    W_mine = my_train(Xz, seed=seed)
    print(seed, "array_equal:", np.array_equal(W_ref, W_mine), "maxdiff:", float(np.abs(W_ref-W_mine).max()))