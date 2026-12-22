import numpy as np
from som_lab import load_iris, train_som, evaluate, schedule, distances

X, Xz, y = load_iris()
rows, cols, steps = 8, 5, 10000

# --- baseline check (seed 42, defaults) ---
W42, info42 = train_som(Xz, seed=42)
m = evaluate(Xz, W42, y, rows, cols)
print("baseline seed42:", {k: round(v,4) if isinstance(v,float) else v for k,v in m.items()})

# --- PC1 of z-scored iris, fixed sign convention ---
U, s, vt = np.linalg.svd(Xz, full_matrices=False)
pc1_dir = vt[0]
if pc1_dir[np.argmax(np.abs(pc1_dir))] < 0:
    pc1_dir = -pc1_dir          # fixed convention
pc1 = Xz @ pc1_dir              # (150,) PC1 score per sample
print("PC1 explained var ratio:", round(float(s[0]**2/(s**2).sum()),3))

# --- my loop, reproducing train_som exactly, with checkpoints ---
def train_ckpts(Xz, seed, steps, rows=8, cols=5, alpha=(0.5,0.01), sigma=(3.0,0.5), ck=500):
    n = len(Xz)
    rng = np.random.default_rng(seed)
    init_rows = rng.integers(0, n, size=rows*cols)
    sample_idx = rng.integers(0, n, size=steps)
    W = Xz[init_rows].astype(float)
    r = np.repeat(np.arange(rows), cols).astype(float)
    c = np.tile(np.arange(cols), rows).astype(float)
    snaps = {}
    for t in range(steps):
        a, s_ = schedule(t, steps, alpha, sigma)
        x = Xz[sample_idx[t]]
        d2 = ((W - x) ** 2).sum(axis=1)
        bmu = int(np.argmin(d2))
        dr = r - bmu // cols
        dc = c - bmu % cols
        h = np.exp(-(dr**2 + dc**2) / (2.0 * s_**2))
        W += a * h[:, None] * (x - W)
        if (t + 1) % ck == 0:
            snaps[t+1] = W.copy()
    return W, sample_idx, snaps

# --- verify exact match on several seeds ---
for sd in [42, 0, 1, 2, 7, 13]:
    Wr, _ = train_som(Xz, seed=sd)
    Wm, si_m, _ = train_ckpts(Xz, sd, steps)
    info_r = train_som(Xz, seed=sd)[1]
    ok = np.array_equal(Wr, Wm) and np.array_equal(info_r["sample_idx"], si_m)
    print(f"seed {sd}: W equal={ok}")
