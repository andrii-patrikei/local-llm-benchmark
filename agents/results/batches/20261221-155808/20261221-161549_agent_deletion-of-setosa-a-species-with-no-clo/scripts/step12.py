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

def run(T, nseeds=20):
    res = {sp: [] for sp in species}
    for seed in range(nseeds):
        a_fix, s_fix = som_lab.schedule(T-1, 10000, (0.5,0.01), (3.0,0.5))
        Wpre = my_train(T, seed)
        own_pre = node_owner(Wpre)
        for sp in species:
            Wp = my_train(T, seed, lesion=sp, lesion_steps=2000, a_fix=a_fix, s_fix=s_fix)
            own_post = node_owner(Wp)
            nodes = [k for k,s in own_pre.items() if s==sp]
            res[sp].append(sum(1 for k in nodes if own_post.get(k)==sp)/len(nodes) if nodes else np.nan)
    ms = {sp: np.nanmean(res[sp]) for sp in species}
    d = np.array(res["setosa"]) - np.array(res["versicolor"])
    print(f"T={T}: setosa={ms['setosa']:.3f} versicolor={ms['versicolor']:.3f} virginica={ms['virginica']:.3f}")
    print(f"  paired setosa-versicolor: mean={np.nanmean(d):+.3f} sd={np.nanstd(d):.3f} "
          f"seeds with setosa>versicolor: {int(np.nansum(d>0))}/{nseeds}")
    return res

for T in (9000, 10000):
    run(T)