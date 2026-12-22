import numpy as np, som_lab

X, Xz, y = som_lab.load_iris()
rows, cols = 8, 5

def periphery_mask(used, rows, cols):
    """used: bool array over nodes; periphery = used node with no 4-conn used neighbour."""
    peri = np.zeros(rows*cols, dtype=bool)
    for k in range(rows*cols):
        if not used[k]:
            continue
        r, c = divmod(k, cols)
        nb = []
        if r > 0: nb.append(k - cols)
        if r < rows-1: nb.append(k + cols)
        if c > 0: nb.append(k - 1)
        if c < cols-1: nb.append(k + 1)
        if not any(used[n] for n in nb):
            peri[k] = True
    return peri

# hand check 3x2 grid, used={0,1,3,5} -> expect peri={0,3,5}, node1 interior
u = np.array([True,True,False, True,False,True])
print("hand check:", periphery_mask(u, 3, 2), "(expect [T,F,F,T,F,T])")
# hand check full 2x2 grid: every node has a used neighbour -> no periphery
print("full grid:", periphery_mask(np.ones(4,bool), 2, 2), "(expect all False)")

results = []
rng = np.random.default_rng(12345)
for seed in range(20):
    W, info = som_lab.train_som(Xz, rows=rows, cols=cols, steps=10000, seed=seed)
    d2 = som_lab.distances(Xz, W)
    assign = np.argmin(d2, axis=1)
    used = np.zeros(rows*cols, dtype=bool); used[np.unique(assign)] = True
    peri = periphery_mask(used, rows, cols)
    disp = np.linalg.norm(W - info["W0"], axis=1)
    top10 = np.argsort(disp)[:10]
    n_used, n_peri = int(used.sum()), int(peri.sum())
    base_rate = n_peri / n_used
    peri_share = float(peri[top10].mean())
    n_top10_used = int(used[top10].sum())
    rand_shares = np.array([peri[rng.choice(np.flatnonzero(used), 10, replace=False)].mean() for _ in range(500)])
    results.append((seed, n_used, n_peri, base_rate, peri_share, n_top10_used, rand_shares.mean(), rand_shares.std()))

for r in results:
    print(f"seed {r[0]:2d} used={r[1]} peri={r[2]} base={r[3]:.3f} top10_peri={r[4]:.2f} top10_used={r[5]} rand_mean={r[6]:.3f} rand_sd={r[7]:.3f}")

shares = np.array([r[4] for r in results]); bases = np.array([r[3] for r in results])
print("mean top10 periphery share:", round(shares.mean(),4), "sd:", round(shares.std(),4), "min:", shares.min(), "max:", shares.max())
print("mean base rate:", round(bases.mean(),4), "range:", bases.min(), "-", bases.max())
print("seeds share>0.50:", int((shares>0.5).sum()), "/20; >0.40:", int((shares>0.4).sum()), "; <0.40:", int((shares<0.4).sum()))
# compare against random 10-of-used baseline
better = sum(1 for r in results if r[4] > r[6])
print("seeds where top10 share > random-10 mean:", better, "/20")
# pooled: total periphery among top10 vs total periphery slots
tot_peri_top = sum(int(round(r[4]*10)) for r in results)
print("pooled periphery in top10:", tot_peri_top, "/ 200")
print("mean displacement stats per seed:", [round(float(np.mean([r for r in results])) ,3)])
