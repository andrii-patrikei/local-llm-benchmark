import som_lab, numpy as np

X, Xz, y = som_lab.load_iris()
n = len(Xz); rows, cols, steps = 8, 5, 10000
alpha = (0.5, 0.01); sigma = (3.0, 0.5)
vv_idx = np.where((y == "versicolor") | (y == "virginica"))[0]
setosa_idx = np.where(y == "setosa")[0]

def my_train(Xz, seed, lesion=None, mode="skip"):
    """Replicates som_lab.train_som draws; lesion=(start,end) removes setosa."""
    rng = np.random.default_rng(seed)
    init_rows = rng.integers(0, n, size=rows * cols)
    sample_idx = rng.integers(0, n, size=steps)
    W = Xz[init_rows].astype(float).copy()
    r = np.repeat(np.arange(rows), cols).astype(float)
    c = np.tile(np.arange(cols), rows).astype(float)
    rng2 = np.random.default_rng([seed, 2])
    rec = {}
    ls, le = (lesion if lesion else (0, 0))
    a_hold, s_hold = som_lab.schedule(ls, steps, alpha, sigma)
    for t in range(steps):
        if ls <= t < le:
            a, s = a_hold, s_hold
            if mode == "skip":
                x_i = sample_idx[t]
                if y[x_i] == "setosa":
                    continue  # no update this step
            else:  # redraw
                x_i = vv_idx[rng2.integers(0, len(vv_idx))]
        else:
            a, s = som_lab.schedule(t, steps, alpha, sigma)
            x_i = sample_idx[t]
        x = Xz[x_i]
        d2 = ((W - x) ** 2).sum(axis=1)
        bmu = int(np.argmin(d2))
        dr = r - bmu // cols; dc = c - bmu % cols
        h = np.exp(-(dr ** 2 + dc ** 2) / (2.0 * s ** 2))
        W += a * h[:, None] * (x - W)
        if t + 1 == ls:      # state just before lesion (after 6000 normal steps)
            rec["W_before"] = W.copy()
        if t + 1 == le:
            rec["W_after"] = W.copy()
    return W, rec

# --- verification: no-lesion must equal som_lab exactly
for seed in (42, 0, 7):
    Wl, _ = my_train(Xz, seed)
    Ws, _ = som_lab.train_som(Xz, seed=seed)
    print("seed", seed, "array_equal:", np.array_equal(Wl, Ws))