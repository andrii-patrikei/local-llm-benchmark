import numpy as np
from som_lab import load_iris, train_som, evaluate, schedule, distances

X, Xz, y = load_iris()
print("species:", np.unique(y, return_counts=True))

# --- baseline reproduction ---
W, info = train_som(Xz, seed=42)
m = evaluate(Xz, W, y, 8, 5)
print("baseline seed42:", {k: (round(v,4) if isinstance(v,float) else v) for k,v in m.items()})

# --- my lesion-capable trainer, must match train_som exactly when no lesion ---
def train_lesion(Xz, y, lesion_step, seed=42, rows=8, cols=5, steps=10_000,
                 alpha=(0.5,0.01), sigma=(3.0,0.5), skip=True):
    """Same draws/updates as train_som; from step lesion_step on, samples of
    species virginica are removed (skip=True: step does nothing;
    skip=False: draw again from the same stream until non-virginica)."""
    n = len(Xz)
    rng = np.random.default_rng(seed)
    init_rows = rng.integers(0, n, size=rows*cols)   # draw 1 first, like train_som
    sample_idx = rng.integers(0, n, size=steps)      # draw 2
    W = Xz[init_rows].astype(float).copy()
    r = np.repeat(np.arange(rows), cols).astype(float)
    c = np.tile(np.arange(cols), rows).astype(float)
    vir = (y == "virginica")
    used = 0
    for t in range(steps):
        a, s = schedule(t, steps, alpha, sigma)
        idx = sample_idx[t]
        if lesion_step is not None and t >= lesion_step and vir[idx]:
            if skip:
                continue
            while vir[idx]:
                idx = int(rng.integers(0, n))
        x = Xz[idx]
        d2 = ((W - x)**2).sum(axis=1)
        bmu = int(np.argmin(d2))
        dr = r - bmu//cols; dc = c - bmu%cols
        h = np.exp(-(dr**2 + dc**2)/(2.0*s**2))
        W += a*h[:,None]*(x - W)
        used += 1
    return W, {"sample_idx": sample_idx, "updates": used}

# verify identity with train_som (no lesion) on several seeds
for sd in (42, 0, 1, 7):
    Wa, _ = train_som(Xz, seed=sd)
    Wb, _ = train_lesion(Xz, y, None, seed=sd)
    print(f"seed {sd}: array_equal={np.array_equal(Wa, Wb)}")

# verify the skip/resample variant differs only after lesion step
Wc, ic = train_lesion(Xz, y, 1000, seed=42)
print("lesion@1000 skip: updates used =", ic["updates"])
Wd, idd = train_lesion(Xz, y, 1000, seed=42, skip=False)
print("lesion@1000 resample: updates used =", idd["updates"])