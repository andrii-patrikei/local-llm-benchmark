import numpy as np, som_lab
X, Xz, y = som_lab.load_iris()
n = len(Xz); rows, cols = 8, 5
species = ["setosa","versicolor","virginica"]

def my_train(T, seed, lesion=None, lesion_steps=0, a_fix=None, s_fix=None):
    rng = np.random.default_rng(seed)
    init_rows = rng.integers(0, n, size=rows*cols)
    sample_idx = rng.integers(0, n, size=T)
    W = Xz[init_rows].astype(float).copy()
    r = np.repeat(np.arange(rows), cols).astype(float)
    c = np.tile(np.arange(cols), rows).astype(float)
    def upd(W, x, a, s, bmu):
        dr = r - bmu//cols; dc = c - bmu % cols
        h = np.exp(-(dr**2+dc**2)/(2.0*s**2))
        W += a*h[:, None]*(x-W)
    for t in range(T):
        a, s = som_lab.schedule(t, 10000, (0.5,0.01), (3.0,0.5))
        x = Xz[sample_idx[t]]
        upd(W, x, a, s, int(np.argmin(((W-x)**2).sum(axis=1))))
    if lesion_steps:
        allowed = np.where(y != lesion)[0] if lesion is not None else np.arange(n)
        for i in rng.choice(allowed, size=lesion_steps):
            x = Xz[i]
            upd(W, x, a_fix, s_fix, int(np.argmin(((W-x)**2).sum(axis=1))))
    return W

def node_owner(W):
    assign = np.argmin(som_lab.distances(Xz, W), axis=1)
    own = {}
    for node in np.unique(assign):
        vals, counts = np.unique(y[assign==node], return_counts=True)
        own[int(node)] = str(vals[int(np.argmax(counts))])
    return own

def run_check(T, nseeds, label):
    shares = {sp: [] for sp in species}
    sizes = {sp: [] for sp in species}
    noles = []
    for seed in range(nseeds):
        a_fix, s_fix = som_lab.schedule(T-1, 10000, (0.5,0.01), (3.0,0.5))
        Wpre = my_train(T, seed)
        own_pre = node_owner(Wpre)
        for sp in species:
            Wpost = my_train(T, seed, lesion=sp, lesion_steps=2000, a_fix=a_fix, s_fix=s_fix)
            own_post = node_owner(Wpost)
            nodes = [k for k, s in own_pre.items() if s == sp]
            sizes[sp].append(len(nodes))
            if nodes:
                kept = sum(1 for k in nodes if own_post.get(k) == sp)
                shares[sp].append(kept/len(nodes))
            else:
                shares[sp].append(np.nan)
        Wnl = my_train(T, seed, lesion_steps=2000, a_fix=a_fix, s_fix=s_fix)
        own_post = node_owner(Wnl)
        noles.append(np.mean([1.0 if own_post.get(k)==s else 0.0 for k,s in own_pre.items()]))
    print(label)
    for sp in species:
        v = np.array(shares[sp], dtype=float)
        print(f"  {sp}: mean={np.nanmean(v):.3f} med={np.nanmedian(v):.3f} "
              f"min={np.nanmin(v):.3f} max={np.nanmax(v):.3f} nan={int(np.isnan(v).sum())} "
              f"avg_nodes={np.mean(sizes[sp]):.1f}")
    allv = np.array([shares[sp] for sp in species], dtype=float).ravel()
    print(f"  mean over species: {np.nanmean(allv):.3f}; no-lesion control={np.mean(noles):.3f}")

run_check(6000, 30, "T=6000, 30 seeds (established mean3 ~0.13, no-lesion 0.94-0.99):")