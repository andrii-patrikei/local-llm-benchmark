import som_lab, numpy as np

X, Xz, y = som_lab.load_iris()
n, steps, rows, cols = len(Xz), 10000, 8, 5
alpha, sigma = (0.5, 0.01), (3.0, 0.5)
r = np.repeat(np.arange(rows), cols).astype(float)
c = np.tile(np.arange(cols), rows).astype(float)

seed = 42
rng = np.random.default_rng(seed)
init_rows = rng.integers(0, n, size=rows*cols)
sample_idx = rng.integers(0, n, size=steps)
W0d = Xz[init_rows].astype(float)
W0n = som_lab.initial_weights(Xz, rows, cols, "normal", seed, 0.05)
Wd = W0d.copy(); Wn = W0n.copy()
mismatch = 0; first_eq = None
for t in range(steps):
    a, s = som_lab.schedule(t, steps, alpha, sigma)
    x = Xz[sample_idx[t]]
    pre = np.abs(Wd - Wn).max()
    d2d = ((Wd - x)**2).sum(axis=1); d2n = ((Wn - x)**2).sum(axis=1)
    bd, bn = int(np.argmin(d2d)), int(np.argmin(d2n))
    if bd != bn: mismatch += 1
    hd = np.exp(-((r-bd//cols)**2+(c-bd%cols)**2)/(2*s*s))
    hn = np.exp(-((r-bn//cols)**2+(c-bn%cols)**2)/(2*s*s))
    dd = a*hd[:,None]*(x-Wd); dn = a*hn[:,None]*(x-Wn)
    Wd += dd; Wn += dn
    post = np.abs(Wd - Wn).max()
    if post == 0.0 and first_eq is None:
        first_eq = t+1
        print(f"seed42: first identical weights after step {first_eq}; BMU mismatches up to then: {mismatch}")
        print(f"  pre-update max|dW| = {pre:.3e}; post = {post}")
        print(f"  max|update_d-update_n| = {np.abs(dd-dn).max():.3e}; ULP of largest weight = {np.spacing(np.abs(Wd).max()):.3e}")
        print(f"  deltas bit-equal: {np.array_equal(dd,dn)}; BMUs equal at that step: {bd==bn}")
        break
print("first_eq:", first_eq)

# shrinkage trace (fresh runs)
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