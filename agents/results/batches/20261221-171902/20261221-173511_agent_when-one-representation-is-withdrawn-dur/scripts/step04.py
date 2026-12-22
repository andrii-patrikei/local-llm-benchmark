import som_lab, numpy as np

X, Xz, y = som_lab.load_iris()
n = len(Xz); rows, cols, steps = 8, 5, 10000
alpha = (0.5, 0.01); sigma = (3.0, 0.5)
vv_idx = np.where((y == "versicolor") | (y == "virginica"))[0]

def my_train(Xz, seed, lesion=None, mode="skip"):
    rng = np.random.default_rng(seed)
    init_rows = rng.integers(0, n, size=rows * cols)
    sample_idx = rng.integers(0, n, size=steps)
    W = Xz[init_rows].astype(float).copy()
    r = np.repeat(np.arange(rows), cols).astype(float)
    c = np.tile(np.arange(cols), rows).astype(float)
    rng2 = np.random.default_rng([seed, 2])
    rec = {}
    ls, le = lesion if lesion else (0, 0)
    a_hold, s_hold = som_lab.schedule(ls, steps, alpha, sigma)
    for t in range(steps):
        if t == ls: rec["W_before"] = W.copy()
        if t == le: rec["W_after"] = W.copy()
        if ls <= t < le:
            a, s = a_hold, s_hold
            if mode == "skip":
                x_i = sample_idx[t]
                if y[x_i] == "setosa":
                    continue
            else:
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
    return W, rec

# re-verify against som_lab (no lesion)
for seed in (42, 0, 7):
    Wl, _ = my_train(Xz, seed)
    Ws, _ = som_lab.train_som(Xz, seed=seed)
    assert np.array_equal(Wl, Ws), seed
print("verification ok")

def vv_stats(W):
    d2 = som_lab.distances(Xz[vv_idx], W)
    b = np.argmin(d2, axis=1)
    used = np.unique(b)
    return len(used), float(np.sqrt(d2.min(axis=1)).mean())

for mode in ("skip", "redraw"):
    out = []
    for seed in range(20):
        W, rec = my_train(Xz, seed, lesion=(6000, 8000), mode=mode)
        Nb, db = vv_stats(rec["W_before"])
        Na, da = vv_stats(rec["W_after"])
        out.append((seed, Nb, Na, Na / Nb, db, da))
    print(f"--- mode {mode} ---")
    print("seed  N_b  N_a  ratio  mdist_b mdist_a")
    for seed, Nb, Na, ratio, db, da in out:
        print(f"{seed:4d} {Nb:3d} {Na:3d} {ratio:6.3f}  {db:6.3f} {da:6.3f}")
    ratios = np.array([o[3] for o in out])
    print(f"ratio>=1.5: {(ratios>=1.5).sum()}/20; <1.5: {(ratios<1.5).sum()}")
    print(f"ratio mean {ratios.mean():.3f} min {ratios.min():.3f} max {ratios.max():.3f}")
    print(f"N_b mean {np.mean([o[1] for o in out]):.1f} N_a mean {np.mean([o[2] for o in out]):.1f}")
    print(f"mdist before {np.mean([o[4] for o in out]):.4f} after {np.mean([o[5] for o in out]):.4f}")