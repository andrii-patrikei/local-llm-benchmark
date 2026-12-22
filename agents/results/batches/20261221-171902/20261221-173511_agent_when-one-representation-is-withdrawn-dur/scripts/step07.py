import som_lab, numpy as np

X, Xz, y = som_lab.load_iris()
n = len(Xz); rows, cols, steps = 8, 5, 10000
alpha = (0.5, 0.01); sigma = (3.0, 0.5)
vv_idx = np.where((y == "versicolor") | (y == "virginica"))[0]

def run(seed, mode):
    rng = np.random.default_rng(seed)
    init_rows = rng.integers(0, n, size=rows * cols)
    sample_idx = rng.integers(0, n, size=steps)
    W = Xz[init_rows].astype(float).copy()
    r = np.repeat(np.arange(rows), cols).astype(float)
    c = np.tile(np.arange(cols), rows).astype(float)
    rng2 = np.random.default_rng([seed, 2])
    a_hold, s_hold = som_lab.schedule(6000, steps, alpha, sigma)
    counts = {}
    for t in range(steps):
        # state after t updates exists at iteration start
        if t == 6000:
            b_all = np.argmin(som_lab.distances(Xz, W), axis=1)
            anyvv = len(np.unique(b_all[vv_idx]))
            majvv = 0
            for node in np.unique(b_all):
                sp = y[b_all == node]
                nvv = int(np.sum((sp == "versicolor") | (sp == "virginica")))
                if nvv > np.sum(sp == "setosa"):
                    majvv += 1
            counts["before"] = (anyvv, majvv)
        if 6000 < t <= 8000 and (t - 6000) % 200 == 0:
            b = np.argmin(som_lab.distances(Xz[vv_idx], W), axis=1)
            counts[t] = len(np.unique(b))
        if 6000 <= t < 8000:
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
    return counts

for mode in ("skip", "redraw"):
    rat_end, rat_max, rat_maj = [], [], []
    Nb_any, Nb_maj, end_a = [], [], []
    for seed in range(20):
        c = run(seed, mode)
        Nb_any.append(c["before"][0]); Nb_maj.append(c["before"][1])
        end_a.append(c[8000])
        rat_end.append(c[8000] / c["before"][0])
        rat_max.append(max(c[k] for k in c if isinstance(k, int)) / c["before"][0])
        rat_maj.append(c[8000] / c["before"][1])
    for name, rr in (("endpoint/Nb_any", rat_end), ("maxwin/Nb_any", rat_max), ("endpoint/majNb", rat_maj)):
        rr = np.array(rr)
        print(f"{mode:6s} {name:18s} mean {rr.mean():.3f} min {rr.min():.3f} max {rr.max():.3f}  >=1.5:{(rr>=1.5).sum():2d}/20 <1.5:{(rr<1.5).sum()}")
    print(f"{mode:6s} Nb_any mean {np.mean(Nb_any):.1f} ({min(Nb_any)}-{max(Nb_any)}); majNb mean {np.mean(Nb_maj):.1f} ({min(Nb_maj)}-{max(Nb_maj)}); N_end mean {np.mean(end_a):.1f}")