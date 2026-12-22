import numpy as np, som_lab

X, Xz, y = som_lab.load_iris()

def rms_delta(rows, cols, s, seed):
    n = len(Xz)
    rng = np.random.default_rng(seed)
    init_rows = rng.integers(0, n, size=rows * cols)
    sample_idx = rng.integers(0, n, size=10000)
    W = Xz[init_rows].astype(float).copy()
    r = np.repeat(np.arange(rows), cols).astype(float)
    c = np.tile(np.arange(cols), rows).astype(float)
    Ws = None
    for t in range(10000):
        if t == 9000:
            Ws = W.copy()
        x = Xz[sample_idx[t]]
        d2 = ((W - x) ** 2).sum(axis=1)
        bmu = int(np.argmin(d2))
        h = np.exp(-((r - bmu // cols) ** 2 + (c - bmu % cols) ** 2) / (2.0 * s ** 2))
        W += 0.01 * h[:, None] * (x - W)
    d = W - Ws
    return float(np.sqrt((d ** 2).mean()))

seeds = range(10)
sigmas = [0.02, 0.05, 0.1, 0.15, 0.2, 0.25, 0.3, 0.35, 0.4]
for rows, cols in [(8, 5), (16, 10)]:
    print(f"=== {rows}x{cols}, low-sigma extension ===")
    for s in sigmas:
        vals = [rms_delta(rows, cols, s, sd) for sd in seeds]
        print(f"sig {s:4.2f}: mean {np.mean(vals):.5f}  min {min(vals):.5f}  max {max(vals):.5f}")