import som_lab, numpy as np

X, Xz, y = som_lab.load_iris()
n = len(Xz); rows, cols, steps = 8, 5, 10000
alpha = (0.5, 0.01); sigma = (3.0, 0.5)
vv_idx = np.where((y == "versicolor") | (y == "virginica"))[0]

def my_train_track(Xz, seed, mode="skip"):
    """Lesion 6000-8000; track v/v node count at every step of the window."""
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
        if ls := 6000 <= t < 8000:
            a, s = a_hold, s_hold
            if mode == "skip":
                x_i = sample_idx[t]
                if y[x_i] == "setosa":
                    pass
                else:
                    x_i = sample_idx[t]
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
        if 6000 <= t < 8000 and (t - 6000) % 200 == 0:
            b = np.argmin(som_lab.distances(Xz[vv_idx], W), axis=1)
            counts[t + 1] = len(np.unique(b))
        if t == 6000:
            b_all = np.argmin(som_lab.distances(Xz, W), axis=1)
            anyvv = len(np.unique(b_all[vv_idx]))
            maj = 0
            for node in np.unique(b_all):
                sp = y[b_all == node]
                _, cnts = np.unique(sp, return_counts=True)
                majv = y[node] if False else None
            # majority-species territory: nodes whose samples' majority is v/v or setosa-free
            majvv = 0
            for node in np.unique(b_all):
                sp = y[b_all == node]
                nvv = np.sum((sp == "versicolor") | (sp == "virginica"))
                nse = np.sum(sp == "setosa")
                if nvv > nse:
                    majvv += 1
            counts["before"] = (anyvv, majvv)
    counts["maxwin"] = max(counts[k] for k in counts if isinstance(k, int))
    return counts

for mode in ("skip", "redraw"):
    rat_end, rat_max, rat_maj = [], [], []
    Nb_any, Nb_maj = [], []
    for seed in range(20):
        c = my_train_track(Xz, seed, mode=mode)
        Nb_any, Nb_maj = c["before"]
        rat_end.append(c[8000] / Nb_any)
        rat_max.append(c["maxwin"] / Nb_any)
        rat_maj.append(c[8000] / Nb_maj)
    for name, rr in (("endpoint/Nb_any", rat_end), ("max-in-window/Nb_any", rat_max), ("endpoint/majN_b", rat_maj)):
        rr = np.array(rr)
        print(f"{mode:6s} {name:22s} mean {rr.mean():.3f}  >=1.5: {(rr>=1.5).sum():2d}/20  <1.5: {(rr<1.5).sum()}")
    print(f"{mode:6s} Nb_any mean {np.mean([c for c in [0]]):.0f}", end="")
    print()
# print Nb stats separately
for mode in ("skip", "redraw"):
    Nb_any, Nb_maj = [], []
    for seed in range(20):
        c = my_train_track(Xz, seed, mode=mode)
        Nb_any.append(c["before"][0]); Nb_maj.append(c["before"][1])
    print(f"{mode}: Nb_any mean {np.mean(Nb_any):.1f} range {min(Nb_any)}-{max(Nb_any)}; Nb_maj mean {np.mean(Nb_maj):.1f} range {min(Nb_maj)}-{max(Nb_maj)}")