import numpy as np
from som_lab import load_iris, train_som, evaluate, schedule, distances

X, Xz, y = load_iris()
vir = (y == "virginica")
surv = ~vir  # setosa + versicolor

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

def counts(Xz, W, y, use_surv_only=False):
    d2 = distances(Xz, W)
    assign = np.argmin(d2, axis=1)
    mask = surv if use_surv_only else np.ones(len(y), bool)
    cnt_all = cnt_surv = 0
    for node in np.unique(assign[mask]):
        sp = y[assign == node]
        u, cts = np.unique(sp, return_counts=True)
        maj = u[cts.argmax()]
        if maj in ("setosa", "versicolor"): cnt_all += 1
        sp2 = sp[mask[assign == node]]
        if len(sp2):
            u2, c2 = np.unique(sp2, return_counts=True)
            if u2[c2.argmax()] in ("setosa", "versicolor"): cnt_surv += 1
    return cnt_all, cnt_surv

seeds = list(range(15))
out = {}
for cond in ("control", "b1000_rs", "c5000_rs", "b1000_sk", "c5000_sk"):
    recs = []
    for sd in seeds:
        if cond == "control":
            W, _ = train_som(Xz, seed=sd)
        else:
            ls = 1000 if cond.startswith("b") else 5000
            W = train_lesion(Xz, y, ls, seed=sd, skip=cond.endswith("sk"))
        ca, cs = counts(Xz, W, y)
        m = evaluate(Xz, W, y, 8, 5)
        recs.append((sd, ca, cs, m["te"], m["nodes_used"]))
    out[cond] = recs

for cond, recs in out.items():
    a = np.array([[r[1], r[2], r[3], r[4]] for r in recs])
    print("%-10s cnt_all=%.2f cnt_surv=%.2f TE=%.4f nodes_used=%.2f" % (cond, a[:,0].mean(), a[:,1].mean(), a[:,2].mean(), a[:,3].mean()))

for variant, idx in (("all", 1), ("surv", 2)):
    for tag in ("sk", "rs"):
        ctrl = np.array([r[idx] for r in out["control"]])
        gb = np.array([r[idx] for r in out["b1000_"+tag]]) - ctrl
        gc = np.array([r[idx] for r in out["c5000_"+tag]]) - ctrl
        print(f"variant={variant} lesion={tag}: gain_b={gb.mean():.2f} gain_c={gc.mean():.2f} "
              f"mean diff={gb.mean()-gc.mean():.2f} seeds |diff|<=1: {int((np.abs(gb-gc)<=1).sum())}/15")

# spatial takeover: control virginica-majority nodes -> what are they in lesion runs?
for tag in ("sk", "rs"):
    fr_b, fr_c = [], []
    for i, sd in enumerate(seeds):
        Wc, _ = train_som(Xz, seed=sd)
        ac = np.argmin(distances(Xz, Wc), axis=1)
        vnodes = set()
        for node in np.unique(ac):
            sp = y[ac == node]; u, cts = np.unique(sp, return_counts=True)
            if u[cts.argmax()] == "virginica": vnodes.add(node)
        for cond, lst in (("b", fr_b), ("c", fr_c)):
            W = out["control"][i] and None
            W = train_lesion(Xz, y, 1000 if cond=="b" else 5000, seed=sd, skip=(tag=="sk"))
            al = np.argmin(distances(Xz, W), axis=1)
            taken = 0
            for node in vnodes:
                sel = al == node
                if sel.sum():
                    sp = y[sel]; u, cts = np.unique(sp, return_counts=True)
                    if u[cts.argmax()] in ("setosa","versicolor"): taken += 1
            lst.append(taken / max(len(vnodes),1))
    print(f"lesion={tag}: fraction of control virginica nodes taken over by vs/ss: "
          f"b={np.mean(fr_b):.2f}  c={np.mean(fr_c):.2f}")