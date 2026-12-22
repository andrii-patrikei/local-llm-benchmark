import som_lab, numpy as np

X, Xz, y = som_lab.load_iris()
n, steps, rows, cols = len(Xz), 10000, 8, 5
alpha, sigma = (0.5, 0.01), (3.0, 0.5)
r = np.repeat(np.arange(rows), cols).astype(float)
c = np.tile(np.arange(cols), rows).astype(float)

# --- (1) mechanism diagnosis for seed 42 ---
seed = 42
rng = np.random.default_rng(seed)
init_rows = rng.integers(0, n, size=rows*cols)
sample_idx = rng.integers(0, n, size=steps)
W0d = Xz[init_rows].astype(float)
W0n = som_lab.initial_weights(Xz, rows, cols, "normal", seed, 0.05)
Wd = W0d.copy(); Wn = W0n.copy()
first_eq, pre_diff, upd_diff, ulp = None, None, None, None
for t in range(steps):
    a, s = som_lab.schedule(t, steps, alpha, sigma)
    x = Xz[sample_idx[t]]
    pre = np.abs(Wd - Wn).max()
    d2d = ((Wd - x)**2).sum(axis=1); d2n = ((Wn - x)**2).sum(axis=1)
    bd, bn = int(np.argmin(d2d)), int(np.argmin(d2n))
    assert bd == bn
    dd = a*np.exp(-((r-bd//cols)**2+(c-bd%cols)**2)/(2*s*s))[:,None]*(x-Wd)
    dn = a*np.exp(-((r-bn//cols)**2+(c-bn%cols)**2)/(2*s*s))[:,None]*(x-Wn)
    Wd += dd; Wn += dn
    post = np.abs(Wd - Wn).max()
    if post == 0.0 and first_eq is None:
        first_eq = t+1; pre_diff = pre; upd_diff = np.abs(dd-dn).max()
        ulp = np.spacing(np.abs(Wd).max())
        print(f"seed42: first identical weights after step {first_eq}")
        print(f"  pre-update max|dW| = {pre_diff:.3e}  post-update = {post}")
        print(f"  max|update_d - update_n| = {upd_diff:.3e}; ULP scale of weights = {ulp:.3e}")
        print(f"  BMUs identical at that step: {bd==bn}; deltas bit-equal: {np.array_equal(dd,dn)}")
        break
# show geometric shrinkage before collapse
Wd = W0d.copy(); Wn = W0n.copy()
for t in range(steps):
    a, s = som_lab.schedule(t, steps, alpha, sigma)
    x = Xz[sample_idx[t]]
    for W in (Wd, Wn):
        d2 = ((W-x)**2).sum(axis=1); bmu = int(np.argmin(d2))
        h = np.exp(-((r-bmu//cols)**2+(c-bmu%cols)**2)/(2*s*s))
        W += a*h[:,None]*(x-W)
    if (t+1) in (30,50,100,150,200,250,300,350,400,450,500):
        print(f"  step {t+1}: max|dW| = {np.abs(Wd-Wn).max():.3e}")