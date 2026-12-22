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
        d2 = ((W - x)**2).sum(axis=1)
        bmu = int(np.argmin(d2))
        dr = r - bmu//cols; dc = c - bmu % cols
        h = np.exp(-(dr**2+dc**2)/(2.0*s_**2))
        W += a * h[:,None] * (x - W)
        if (t+1) % ck == 0: snaps[t+1] = W.copy()
    return snaps

seeds = list(range(12))
flips_after3000 = 0; pur3000 = {}; first90 = {}
signs_at = {}
nodeflip = 0
for sd in seeds:
    snaps = train_ckpts(sd)
    pts = sorted(snaps)
    sgn = []; sgn_node = []
    for p in pts:
        d2 = distances(Xz, snaps[p])
        assign = np.argmin(d2, axis=1)
        colv = assign % cols                      # sample-level: BMU column
        ccorr = np.corrcoef(colv, pc1)[0,1]
        sgn.append(np.sign(ccorr))
        # node-level secondary: node column vs node weight projected on PC1
        wproj = snaps[p] @ pc1_dir
        nc = np.arange(rows*cols) % cols
        sgn_node.append(np.sign(np.corrcoef(nc, wproj)[0,1]))
    # sign flips among checkpoints from 3000 onward (compare consecutive)
    idx3000 = pts.index(3000)
    f = any(sgn[i] != sgn[i-1] for i in range(idx3000, len(pts)))
    fn = any(sgn_node[i] != sgn_node[i-1] for i in range(idx3000, len(pts)))
    flips_after3000 += f; nodeflip += fn
    pur3000[sd] = evaluate(Xz, snaps[3000], y, rows, cols)["purity"]
    first90[sd] = next((p for p in pts if evaluate(Xz, snaps[p], y, rows, cols)["purity"] >= 0.90), None)
    signs_at[sd] = sgn[idx3000]

n_lowpur = sum(1 for v in pur3000.values() if v < 0.90)
n_stable = 12 - flips_after3000
print("seeds with NO sign flip after step 3000 (sample-level):", n_stable, "/12  (flips:", flips_after3000, ")")
print("seeds with NO sign flip after step 3000 (node-level):", 12-nodeflip, "/12")
print("purity at step 3000:", {sd: round(v,3) for sd,v in pur3000.items()})
print("seeds with purity<0.90 at 3000:", n_lowpur, "/12")
print("first step purity>=0.90:", first90)
print("sign at step 3000:", signs_at)
