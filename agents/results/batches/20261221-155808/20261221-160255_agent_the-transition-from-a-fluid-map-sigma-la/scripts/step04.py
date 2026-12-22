import numpy as np, som_lab

X, Xz, y = som_lab.load_iris()

def my_train_snap(Xz, rows, cols, steps, alpha_c, sigma_c, seed, snap_at):
    n = len(Xz)
    rng = np.random.default_rng(seed)
    init_rows = rng.integers(0, n, size=rows * cols)
    sample_idx = rng.integers(0, n, size=steps)
    W = Xz[init_rows].astype(float).copy()
    r = np.repeat(np.arange(rows), cols).astype(float)
    c = np.tile(np.arange(cols), rows).astype(float)
    for t in range(steps):
        if t == snap_at:
            Ws = W.copy()
        x = Xz[sample_idx[t]]
        d2 = ((W - x) ** 2).sum(axis=1)
        bmu = int(np.argmin(d2))
        h = np.exp(-((r - bmu // cols) ** 2 + (c - bmu % cols) ** 2) / (2.0 * sigma_c ** 2))
        W += alpha_c * h[:, None] * (x - W)
    return W, Ws

def rms_delta(W, Ws):
    d = W - Ws
    return float(np.sqrt((d ** 2).mean()))

seeds = list(range(10))
sigmas = [round(0.2 + 0.1 * i, 1) for i in range(19)]

for rows, cols in [(8, 5), (16, 10)]:
    print(f"=== {rows}x{cols} grid, RMS weight change over last 1000 steps (rows=sigma, cols=seeds) ===")
    tab = np.zeros((len(sigmas), len(seeds)))
    for i, s in enumerate(sigmas):
        for j, sd in enumerate(seeds):
            W, Ws = my_train_snap(Xz, rows, cols, 10000, 0.01, s, sd, 9000)
            tab[i, j] = rms_delta(W, Ws)
    hdr = "sig  " + "".join(f"{sd:>9d}" for sd in seeds) + "   mean"
    print(hdr)
    for i, s in enumerate(sigmas):
        print(f"{s:4.1f} " + "".join(f"{tab[i,j]:9.5f}" for j in range(len(seeds))) + f"  {tab[i].mean():8.5f}")
    np.save(f"tmp_tab_{rows}x{cols}.npy", tab)