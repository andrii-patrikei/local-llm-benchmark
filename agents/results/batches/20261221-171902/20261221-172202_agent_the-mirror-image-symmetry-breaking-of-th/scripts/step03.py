import numpy as np
from som_lab import load_iris, evaluate, schedule, distances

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

flip_seeds = []
for sd in range(12):
    Wf, snaps = train_ckpts(sd)
    sgn = []
    for p in sorted(snaps):
        assign = np.argmin(distances(Xz, snaps[p]), axis=1)
        sgn.append(np.corrcoef(assign % cols, pc1)[0,1])
    pts = sorted(snaps); i0 = pts.index(3000)
    s_ = np.sign(sgn[i0:])
    flips = [pts[i] for i in range(i0+1, len(pts)) if np.sign(sgn[i]) != np.sign(sgn[i-1])]
    if flips: flip_seeds.append(sd)
    if sd in (0, 5):  # show magnitudes for two seeds (one flips, one stable)
        print(f"seed {sd} corr values 2500..10000:", np.round(sgn[5:], 3))

print("flip seeds:", flip_seeds)

# purity at early steps for seed 0
Wf, snaps = train_ckpts(0)
d2_0 = distances(Xz, Xz[np.random.default_rng(0).integers(0,150,size=40)])
print("seed0 purity at init rows: ", round(evaluate.__doc__ is not None and float(evaluate(Xz, snaps[500], y, rows, cols)["purity"]),3), "(step500)")
print("seed0 purity 1000..3000:", [round(evaluate(Xz, snaps[p], y, rows, cols)["purity"],3) for p in (1000,1500,2000,2500,3000)])