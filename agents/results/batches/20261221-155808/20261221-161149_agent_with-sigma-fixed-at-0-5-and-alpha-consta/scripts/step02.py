import numpy as np, som_lab
from som_lab import load_iris, train_som, evaluate, schedule

X, Xz, y = load_iris()

# 1) baseline check
W, info = train_som(Xz, seed=42)
m = evaluate(Xz, W, y, 8, 5)
print("baseline:", {k: round(v,4) if isinstance(v,float) else v for k,v in m.items()})

# 2) constant-schedule check: schedule(t, steps, (a,a), (s,s)) == (a,s)
a, s = 0.01, 0.5
ts = np.arange(0, 9999, 997)
vals = {schedule(t, 10000, (a,a), (s,s)) for t in ts}
print("constant schedule values:", vals)

# 3) verify the steps=8000 trick: replicate train_som loop, capture W at step 8000
seed = 0
n = len(Xz)
rng = np.random.default_rng(seed)
init_rows = rng.integers(0, n, size=40)
sample_idx = rng.integers(0, n, size=10000)
W0 = Xz[init_rows].astype(float)
W = W0.copy()
r = np.repeat(np.arange(8), 5).astype(float)
c = np.tile(np.arange(5), 8).astype(float)
alpha_c, sigma_c = (0.01, 0.01), (0.5, 0.5)
for t in range(10000):
    aa, ss = schedule(t, 10000, alpha_c, sigma_c)
    x = Xz[sample_idx[t]]
    d2 = ((W - x)**2).sum(axis=1)
    bmu = int(np.argmin(d2))
    dr = r - bmu//5; dc = c - bmu%5
    h = np.exp(-(dr**2 + dc**2)/(2.0*ss**2))
    W += aa * h[:,None] * (x - W)
    if t == 7999:
        W_at_8000 = W.copy()

W_lab8, info8 = train_som(Xz, steps=8000, alpha=alpha_c, sigma=sigma_c, seed=seed)
print("sample_idx matches first 8000:", np.array_equal(info8["sample_idx"], sample_idx[:8000]))
print("W at step 8000 identical:", np.array_equal(W_at_8000, W_lab8))