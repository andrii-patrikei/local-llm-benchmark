import numpy as np, som_lab

X, Xz, y = som_lab.load_iris()
rows, cols = 8, 5

def periphery_mask(used, rows, cols):
    m = np.zeros(rows*cols, dtype=bool)
    m[used] = True
    for k in range(rows*cols):
        r, c = divmod(k, cols)
        nb = []
        if r > 0: nb.append(k - cols)
        if r < rows-1: nb.append(k + cols)
        if c > 0: nb.append(k - 1)
        if c < cols-1: nb.append(k + 1)
        if m[k] and not any(m[n] for n in nb):
            m[k] = True  # periphery
    return m

# sanity check the periphery helper on a tiny hand example (3x2 grid)
used = np.array([True,True,False, True,False,True])  # nodes 0,1,3,5 used in 3x2
# neighbors: 0-1,0-3? 3 is row1 col1 -> 4-connected to 1 and 5? node3: nb = 1(row0c1),5(row2? no rows=3 -> row indices 0..2)
pm = periphery_mask(used, 3, 2)
print("hand check periphery:", pm)  # expect: 0 (nb 1,2 -> 2 unused => periph), 1 (nb 0,3, unused? cols=2: nb of 1: 0,3 -> both used => interior), 3 (nb 1,5,2? node3 row1 col1: nb rows: 1,5; cols: 2 -> 2 unused => periph), 5 (nb 3,4 -> 4 unused => periph)

results = []
rng = np.random.default_rng(12345)
for seed in range(20):
    W, info = som_lab.train_som(Xz, rows=rows, cols=cols, steps=10000, seed=seed)
    d2 = som_lab.distances(Xz, W)
    assign = np.argmin(d2, axis=1)
    used = np.unique(assign)
    pmask = periphery_mask(used, rows, cols)
    disp = np.linalg.norm(W - info["W0"], axis=1)
    top10 = np.argsort(disp)[:10]  # smallest displacement, ties by index
    n_used = len(used)
    n_peri = int(pmask.sum())
    base_rate = n_peri / n_used
    peri_share = float(pmask[top10].mean())
    n_top10_used = int(np.isin(top10, used).sum())
    # random 10-of-used baseline
    rand_shares = np.array([pmask[rng.choice(used, size=10, replace=False)].mean() for _ in range(200)])
    results.append((seed, n_used, n_peri, base_rate, peri_share, n_top10_used, rand_shares.mean(), rand_shares.std(), float(disp.mean())))

for r in results:
    print(f"seed {r[0]:2d} used={r[1]} peri={r[2]} base={r[3]:.3f} top10_peri={r[4]:.2f} top10_used={r[5]} rand_mean={r[6]:.3f} rand_sd={r[7]:.3f}")

shares = np.array([r[4] for r in results])
bases = np.array([r[3] for r in results])
print("mean top10 periphery share:", shares.mean(), "sd:", shares.std())
print("mean base rate:", bases.mean(), "sd:", bases.std())
print("seeds with share>0.50:", int((shares>0.5).sum()), "/20; >0.40:", int((shares>0.4).sum()), "; <0.40:", int((shares<0.4).sum()))
print("seeds where top10 share exceeds its random-baseline mean:", sum(1 for r in results if r[4] > r[6]), "/20")
