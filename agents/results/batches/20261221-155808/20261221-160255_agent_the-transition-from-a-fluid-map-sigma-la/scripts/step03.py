import numpy as np, som_lab, time

X, Xz, y = som_lab.load_iris()

def my_train(Xz, rows, cols, steps, alpha_c, sigma_c, seed, snapshot=None):
    n = len(Xz)
    rng = np.random.default_rng(seed)
    init_rows = rng.integers(0, n, size=rows * cols)
    sample_idx = rng.integers(0, n, size=steps)
    W0 = Xz[init_rows].astype(float)
    W = W0.copy()
    r = np.repeat(np.arange(rows), cols).astype(float)
    c = np.tile(np.arange(cols), rows).astype(float)
    snaps = {}
    a, s = alpha_c, sigma_c  # constant schedule
    for t in range(steps):
        if snapshot and t == snapshot:
            snaps[t] = W.copy()
        x = Xz[sample_idx[t]]
        d2 = ((W - x) ** 2).sum(axis=1)
        bmu = int(np.argmin(d2))
        dr = r - bmu // cols
        dc = c - bmu % cols
        h = np.exp(-(dr ** 2 + dc ** 2) / (2.0 * s ** 2))
        W += a * h[:, None] * (x - W)
    return W, snaps, sample_idx

# verify against som_lab with constant alpha=0.01, sigma=0.5, several seeds
for seed in (42, 0, 1, 2):
    W_ref, info = som_lab.train_som(Xz, 8, 5, 10000, alpha=(0.01,0.01), sigma=(0.5,0.5), seed=seed)
    W_my, snaps, sidx = my_train(Xz, 8, 5, 10000, 0.01, 0.5, seed)
    print(seed, "W equal:", np.array_equal(W_ref, W_my), "sample order equal:", np.array_equal(sidx, info["sample_idx"]))
# also verify default schedule case
W_ref, info = som_lab.train_som(Xz, seed=42)
W_my, _, _ = my_train(Xz, 8, 5, 10000, 0.01, 0.5, 42)  # different settings, just check it runs
t0 = time.time()
for seed in range(10):
    W_ref, _ = som_lab.train_som(Xz, 16, 10, 10000, alpha=(0.01,0.01), sigma=(0.5,0.5), seed=seed)
print("16x10 per-run time:", round((time.time()-t0)/10, 3), "s")