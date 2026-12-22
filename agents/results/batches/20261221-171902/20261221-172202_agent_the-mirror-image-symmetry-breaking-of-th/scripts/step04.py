import numpy as np
from som_lab import load_iris, train_som, evaluate, schedule, distances

X, Xz, y = load_iris()
rows, cols, steps, ck = 8, 5, 10000, 500
U, s, vt = np.linalg.svd(Xz, full_matrices=False)
pc1_dir = vt[0]
if pc1_dir[np.argmax(np.abs(pc1_dir))] < 0: pc1_dir = -pc1_dir
pc1 = Xz @ pc1_dir

def train_ckpts(seed):
    n = len(Xz)
    rng = np.random.default_rng(seed)
    init_rows = rng.integers(0, n, size=rows*cols)
    sample_idx = rng.integers(0, n, size=steps)
    W = Xz[init_rows].astype(float)
    r = np.repeat(np.arange(rows), cols).astype(float)
    c = np.tile(np.arange(cols), rows).astype(float)
    snaps = {}
    for t in range(steps):
        a, s_ = schedule(t, steps, (0.5,0.01), (3.0,0.5))
        x = Xz[sample_idx[t]]
        d2 = ((W-x)**2).sum(axis=1)
        bmu = int(np.argmin(d2))
        dr = r - bmu//cols; dc = c - bmu % cols
        h = np.exp(-(dr**2+dc**2)/(2.0*s_**2))
        W += a*h[:,None]*(x-W)
        if (t+1) % ck == 0: snaps[t+1] = W.copy()
    return W, snaps

convA = convB = 0
first90 = {}
pur3000 = []
corr3000 = []
for sd in range(12):
    Wm, snaps = train_ckpts(sd)
    Wr, info = train_som(Xz, seed=sd)
    assert np.array_equal(Wm, Wr), sd
    pts = sorted(snaps); i0 = pts.index(3000)
    sg = [np.sign(np.corrcoef(np.argmin(distances(Xz, snaps[p]),axis=1) % cols, pc1)[0,1]) for p in pts]
    # Convention A: any change involving checkpoint 3000 or later (2500->3000 counts)
    if any(sg[i]!=sg[i-1] for i in range(i0, len(sg))): convA += 1
    # Convention B: sign constant across checkpoints 3000..10000
    if len(set(sg[i0:])) > 1: convB += 1
    pur3000.append(evaluate(Xz, snaps[3000], y, rows, cols)["purity"])
    corr3000.append(np.corrcoef(np.argmin(distances(Xz, snaps[3000]),axis=1)%cols, pc1)[0,1])
    first90[sd] = next(p for p in pts if evaluate(Xz, snaps[p], y, rows, cols)["purity"] >= 0.90)

print("all 12 seeds: final W matches train_som exactly")
print("seeds with a flip involving checkpoints >=3000 (conv A):", convA)
print("seeds with sign NOT constant over 3000..10000 (conv B):", convB)
print("purity at 3000: min %.3f max %.3f; below 0.90: %d/12" % (min(pur3000), max(pur3000), sum(1 for v in pur3000 if v<0.90)))
print("first step purity>=0.90:", first90)
print("|corr(column,PC1)| at step 3000: min %.3f max %.3f" % (min(abs(v) for v in corr3000), max(abs(v) for v in corr3000)))