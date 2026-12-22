import numpy as np, som_lab

X, Xz, y = som_lab.load_iris()
n, p = Xz.shape
rows, cols = 8, 5
A0, A1 = 0.5, 0.01
S0, S1 = 3.0, 0.5
STEPS = 10000

def my_train(Xz, T, seed, lesion=None, lesion_steps=0):
    """Reproduces train_som draws; trains T steps with the 10k schedule,
    then (if lesion) continues lesion_steps with alpha,sigma fixed at the
    values at step T-1, showing only samples of species != lesion."""
    rng = np.random.default_rng(seed)
    init_rows = rng.integers(0, n, size=rows*cols)
    sample_idx = rng.integers(0, n, size=T)
    W = Xz[init_rows].astype(float).copy()
    r = np.repeat(np.arange(rows), cols).astype(float)
    c = np.tile(np.arange(cols), rows).astype(float)
    def upd(W, x, a, s, bmu):
        dr = r - bmu // cols; dc = c - bmu % cols
        h = np.exp(-(dr**2 + dc**2) / (2.0*s**2))
        W += a * h[:, None] * (x - W)
    for t in range(T):
        a, s = som_lab.schedule(t, STEPS, (A0, A1), (S0, S1))
        x = Xz[sample_idx[t]]
        bmu = int(np.argmin(((W - x)**2).sum(axis=1)))
        upd(W, x, a, s, bmu)
    if lesion is not None:
        a, s = som_lab.schedule(T-1, STEPS, (A0, A1), (S0, S1))
        allowed = np.where(y != lesion)[0]
        lidx = rng.choice(allowed, size=lesion_steps)
        for i in lidx:
            x = Xz[i]
            bmu = int(np.argmin(((W - x)**2).sum(axis=1)))
            upd(W, x, a, s, bmu)
    return W

# verify: my_train with T=10000, no lesion == train_som baseline
W_lab, info = som_lab.train_som(Xz, seed=42)
W_mine = my_train(Xz, 10000, 42)
print("array_equal W:", np.array_equal(W_lab, W_mine))
ev = som_lab.evaluate(Xz, W_mine, y, rows, cols)
print({k: (round(v,4) if isinstance(v,float) else v) for k,v in ev.items()})