import numpy as np
from som_lab import load_iris, train_som, evaluate, schedule, distances

X, Xz, y = load_iris()
vir = (y == "virginica")

def train_lesion(Xz, y, lesion_step, seed=42, rows=8, cols=5, steps=10_000,
                 alpha=(0.5,0.01), sigma=(3.0,0.5), skip=True):
    n = len(Xz)
    rng = np.random.default_rng(seed)
    init_rows = rng.integers(0, n, size=rows*cols)
    sample_idx = rng.integers(0, n, size=steps)
    W = Xz[init_rows].astype(float).copy()
    r = np.repeat(np.arange(rows), cols).astype(float)
    c = np.tile(np.arange(cols), rows).astype(float)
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
    return W

def vs_ss_count(Xz, W, y):
    """nodes whose assigned samples' majority species is setosa or versicolor"""
    assign = np.argmin(distances(Xz, W), axis=1)
    cnt = 0
    for node in np.unique(assign):
        sp = y[assign == node]
        _, counts = np.unique(sp, return_counts=True)
        maj = np.unique(sp)[counts.argmax()]
        if maj in ("setosa", "versicolor"):
            cnt += 1
    return cnt

seeds = list(range(15))
res = {}
for cond in ("control", "b1000", "c5000"):
    rows_out = []
    for sd in seeds:
        if cond == "control":
            W = train_som(Xz, seed=sd)
        elif cond == "b1000":
            W = train_lesion(Xz, y, 1000, seed=sd, skip=True)
        else:
            W = train_lesion(Xz, y, 5000, seed=sd, skip=True)
        m = evaluate(Xz, W, y, 8, 5)
        rows_out.append((sd, vs_ss_count(Xz, W, y), m["qe"], m["te"], m["nodes_used"], m["purity"]))
    res[cond] = rows_out
    arr = np.array([[r[1], r[2], r[3], r[4], r[5]] for r in rows_out])
    print(cond, "mean vs+ss nodes=%.2f  QE=%.4f  TE=%.4f  nodes_used=%.2f  purity=%.4f"
          % (arr[:,0].mean(), arr[:,1].mean(), arr[:,2].mean(), arr[:,3].mean(), arr[:,4].mean()))

ctrl = np.array([r[1] for r in res["control"]])
b = np.array([r[1] for r in res["b1000"]])
c = np.array([r[1] for r in res["c5000"]])
gb, gc = b - ctrl, c - ctrl
print("gain (b): mean=%.2f  per-seed=%s" % (gb.mean(), gb.tolist()))
print("gain (c): mean=%.2f  per-seed=%s" % (gc.mean(), gc.tolist()))
te_b = np.array([r[3] for r in res["b1000"]]); te_c = np.array([r[3] for r in res["c5000"]])
nu_b = np.array([r[4] for r in res["b1000"]]); nu_c = np.array([r[4] for r in res["c5000"]])
print("TE b mean=%.4f  TE c mean=%.4f  per-seed diff(c-b)=%s" % (te_b.mean(), te_c.mean(), (te_c-te_b).tolist()))
print("nodes_used b mean=%.2f c mean=%.2f  per-seed (c-b)=%s" % (nu_b.mean(), nu_c.mean(), (nu_c-nu_b).tolist()))
print("|gain_b - gain_c| <= 1 in %d/15 seeds" % int((np.abs(gb-gc) <= 1).sum()))