import numpy as np, som_lab
X, Xz, y = som_lab.load_iris()
is_set = np.array([s == "setosa" for s in y])
is_vv  = ~is_set

def my_train(Xz, steps, alpha, sigma, seed, rows, cols, snap_at):
    """Replicate som_lab loop; return (W_final, W_at_snap)."""
    n = len(Xz)
    rng = np.random.default_rng(seed)
    init_rows = rng.integers(0, n, size=rows * cols)
    sample_idx = rng.integers(0, n, size=steps)
    W = Xz[init_rows].astype(float)
    r = np.repeat(np.arange(rows), cols).astype(float)
    c = np.tile(np.arange(cols), rows).astype(float)
    W_snap = None
    for t in range(steps):
        a, s = som_lab.schedule(t, steps, alpha, sigma)
        x = Xz[sample_idx[t]]
        d2 = ((W - x) ** 2).sum(axis=1)
        bmu = int(np.argmin(d2))
        dr = r - bmu // cols; dc = c - bmu % cols
        h = np.exp(-(dr**2 + dc**2) / (2.0 * s**2))
        W += a * h[:, None] * (x - W)
        if t + 1 == snap_at:
            W_snap = W.copy()
    return W, W_snap

# verify against som_lab (seed 42)
W_lab, info_lab = som_lab.train_som(Xz, seed=42)
W_my, snap_my = my_train(Xz, 10000, (0.5,0.01), (3.0,0.5), 42, 8, 5, 5000)
print("array_equal final:", np.array_equal(W_my, W_lab))

# ---- Reading A: paired maps steps=5000 vs steps=10000 (same seed) ----
resA = []
for seed in range(20):
    W5, _ = som_lab.train_som(Xz, steps=5000, seed=seed)
    W10, _ = som_lab.train_som(Xz, steps=10000, seed=seed)
    b5 = som_lab.node_species(Xz, W5, y)
    b10 = som_lab.node_species(Xz, W10, y)
    ch = b5 != b10
    resA.append((seed, ch[is_set].mean(), ch[is_vv].mean(),
                 ch[~is_set].sum()/max(ch.sum(),1), ch.sum()))

# ---- Reading B: within one 10000-step run, W@5000 vs W@10000 ----
resB = []
for seed in range(20):
    W10, W5 = my_train(Xz, 10000, (0.5,0.01), (3.0,0.5), seed, 8, 5, 5000)
    b5 = np.argmin(som_lab.distances(Xz, W5), axis=1)
    b10 = np.argmin(som_lab.distances(Xz, W10), axis=1)
    ch = b5 != b10
    resB.append((seed, ch[is_set].mean(), ch[is_vv].mean(),
                 ch[~is_set].sum()/max(ch.sum(),1), ch.sum()))

for name, res in [("A two-runs", resA), ("B within-run", resB)]:
    setr = np.array([r[1] for r in res]); vvr = np.array([r[2] for r in res])
    sh = np.array([r[3] for r in res]); tot = np.array([r[4] for r in res])
    print(name)
    print(" setosa change: mean %.3f range %.2f-%.2f  seeds<5%%: %d/20" % (setr.mean(), setr.min(), setr.max(), (setr<0.05).sum()))
    print(" vv   change: mean %.3f range %.2f-%.2f  seeds>=20%%: %d/20" % (vvr.mean(), vvr.min(), vvr.max(), (vvr>=0.20).sum()))
    print(" share of changes on vv: mean %.3f range %.2f-%.2f  seeds>=60%%: %d/20" % (sh.mean(), sh.min(), sh.max(), (sh>=0.60).sum()))
    print(" setosa>=vv per seed:", int((setr>=vvr).sum()), " total changes: mean %.1f" % tot.mean())
    print(" per-seed (set,vv,share,tot):")
    for r in res: print("  seed %2d: %.2f %.2f %.2f %3d" % (r[0], r[1], r[2], r[3], r[4]))