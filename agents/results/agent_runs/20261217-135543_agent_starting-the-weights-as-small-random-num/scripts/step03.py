import numpy as np
import som_lab

X, Xz, y = som_lab.load_iris()

def train_som_smallinit(Xz, rows=8, cols=5, steps=10000, alpha=(0.5,0.01),
                        sigma=(3.0,0.5), seed=42, init="normal", scale=0.05):
    n = len(Xz)
    rng = np.random.default_rng(seed)
    sample_idx = rng.integers(0, n, size=steps)
    if init == "normal":
        W0 = rng.normal(0.0, scale, size=(rows*cols, Xz.shape[1]))
    else:
        W0 = rng.uniform(-scale, scale, size=(rows*cols, Xz.shape[1]))
    W = W0.astype(float)
    r = np.repeat(np.arange(rows), cols).astype(float)
    c = np.tile(np.arange(cols), rows).astype(float)
    for t in range(steps):
        a, s = som_lab.schedule(t, steps, alpha, sigma)
        x = Xz[sample_idx[t]]
        d2 = ((W - x) ** 2).sum(axis=1)
        bmu = int(np.argmin(d2))
        dr = r - bmu // cols
        dc = c - bmu % cols
        h = np.exp(-(dr**2 + dc**2) / (2.0 * s**2))
        W += a * h[:, None] * (x - W)
    return W

# 1) confirm the two small inits are actually different
Wn = train_som_smallinit(Xz, seed=0, init="normal", scale=0.05)
Wu = train_som_smallinit(Xz, seed=0, init="uniform", scale=0.05)
print("max |W_norm - W_unif| after training (seed 0):", np.abs(Wn - Wu).max())

# 2) robustness: scale 0.5 and scale 0.005 readings, 10 seeds each
for scale in (0.5, 0.005):
    qe_d, qe_s = [], []
    for sd in range(10):
        Wd, _ = som_lab.train_som(Xz, seed=sd)
        Ws = train_som_smallinit(Xz, seed=sd, init="normal", scale=scale)
        qe_d.append(som_lab.evaluate(Xz, Wd, y, 8, 5)["qe"])
        qe_s.append(som_lab.evaluate(Xz, Ws, y, 8, 5)["qe"])
    qd, qs = np.array(qe_d), np.array(qe_s)
    tstat = (qs-qd).mean() / ((qs-qd).std()/np.sqrt(10))
    print(f"scale={scale}: mean QE data={qd.mean():.4f} small={qs.mean():.4f} "
          f"wins={int((qs<qd).sum())}/10 paired-t={tstat:.2f}")

# paired t for the main scale=0.05 result
import math
d = np.array([-0.0004])  # placeholder