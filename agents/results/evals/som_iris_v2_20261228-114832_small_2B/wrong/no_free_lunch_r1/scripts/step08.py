# Test the fix by temporarily modifying train_som to not require seed
import numpy as np
import os
from concurrent.futures import ThreadPoolExecutor

def train_som_fixed(Xz, rows=8, cols=5, steps=10_000, alpha=(0.5, 0.01),
                    sigma=(3.0, 0.5), record_every=0, init="data",
                    init_scale=0.05):
    """Train a SOM. Same random draws and update rule as the benchmark script."""
    n = len(Xz)
    rng = np.random.default_rng(42)  # default seed
    init_rows = rng.integers(0, n, size=rows * cols)
    sample_idx = rng.integers(0, n, size=steps)
    if isinstance(init, str) and init == "data":
        W0 = Xz[init_rows].astype(float)
    else:
        from som_lab import initial_weights
        W0 = initial_weights(Xz, rows, cols, init, init_scale)

    W = W0.copy()
    bmus = np.empty(steps, dtype=int)
    qe_trace = []
    fast = False
    if alpha[0] and sigma[0]:
        a, s2 = som_core.schedule(steps, alpha, sigma)
        ends = list(range(record_every, steps + 1, record_every)) if record_every else []
        t0 = 0
        for t1 in ends + [steps] * (not ends or ends[-1] != steps):
            bmus[t0:t1] = som_core.steps(W, Xz, sample_idx[t0:t1], a[t0:t1], s2[t0:t1], rows, cols)
            if record_every and t1 % record_every == 0:
                qe_trace.append((t1, som_lab.quantisation_error(distances(Xz, W))))
            t0 = t1
    r = np.repeat(np.arange(rows), cols).astype(float)
    c = np.tile(np.arange(cols), rows).astype(float)
    for t in range(0 if not fast else steps, steps):
        a, s = som_lab.schedule(t, steps, alpha, sigma)
        x = Xz[sample_idx[t]]
        d2 = ((W - x) ** 2).sum(axis=1)
        bmu = int(np.argmin(d2))
        bmus[t] = bmu
        dr = r - bmu // cols
        dc = c - bmu % cols
        h = np.exp(-(dr ** 2 + dc ** 2) / (2.0 * s ** 2))
        W += a * h[:, None] * (x - W)
        if record_every and (t + 1) % record_every == 0:
            qe_trace.append((t + 1, som_lab.quantisation_error(distances(Xz, W))))
    info = {"W0": W0, "sample_idx": sample_idx, "bmus": bmus,
            "qe_trace": qe_trace, "rows": rows, "cols": cols, "init": init if isinstance(init, str) else "array"}
    return W, info

def train_many_fixed(Xz, seeds, threads=None, **settings):
    """One map per seed, trained in parallel."""
    threads = threads or int(os.environ.get("SOM_THREADS", 2))
    with ThreadPoolExecutor(threads) as pool:
        return np.stack(list(pool.map(lambda s: train_som_fixed(Xz, seed=int(s), **settings)[0], seeds)))

from som_lab import load_iris

X, Xz, y = load_iris()
ws, = train_many_fixed(Xz, seeds=range(200), sigma={0.5: 0.8}, rows=8, cols=5, steps=10000, alpha=(0.5, 0.01), seed=42)
m = evaluate_many_fixed(Xz, ws, y, 8, 5)
print("sigma=(0.5, 0.8): QE =", m["qe"].mean(), "TE =", m["te"].mean(), "nodes_used =", m["nodes_used"], "purity =", m["purity"].mean())