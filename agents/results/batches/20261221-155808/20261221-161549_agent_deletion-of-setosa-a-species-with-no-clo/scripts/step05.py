import numpy as np, som_lab
X, Xz, y = som_lab.load_iris()
n = len(Xz); rows, cols = 8, 5
species = ["setosa", "versicolor", "virginica"]

def pre_ownership(W, Xz, y, rows, cols):
    assign = np.argmin(som_lab.distances(Xz, W), axis=1)
    own = {}
    for node in np.unique(assign):
        _, counts = np.unique(y[assign == node], return_counts=True)
        own[node] = species[int(np.argmax(counts))]
    return own

def retention(Wpre, Wpost):
    own_pre = pre_ownership(Wpre, Xz, y, rows, cols)
    assign = np.argmin(som_lab.distances(Xz, Wpost), axis=1)
    post_own = pre_ownership(Wpost, Xz, y, rows, cols)  # majority per node post
    out = {}
    for sp in species:
        nodes = [k for k, s in own_pre.items() if s == sp]
        kept = sum(1 for k in nodes if post_own.get(k) == sp)
        out[sp] = (kept / len(nodes), len(nodes), kept)
    return out

# reuse my_train from step04 (re-define here)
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
        a, s = a_fix, s_fix
        allowed = np.where(y != lesion)[0] if lesion is not None else np.arange(n)
        for i in rng.choice(allowed, size=lesion_steps):
            x = Xz[i]
            upd(W, x, a, s, int(np.argmin(((W-x)**2).sum(axis=1))))
    return W

def run_check(T, nseeds, label):
    shares = {sp: [] for sp in species}
    for seed in range(nseeds):
        a_fix, s_fix = som_lab.schedule(T-1, 10000, (0.5,0.01), (3.0,0.5))
        Wpre = my_train(T, seed)
        for sp in species:
            Wpost = my_train(T, seed, lesion=sp, lesion_steps=2000, a_fix=a_fix, s_fix=s_fix)
            shares[sp].append(retention(Wpre, Wpost)[sp][0])
    means = {sp: np.mean(shares[sp]) for sp in species}
    print(label, "mean shares:", {sp: round(m,3) for sp,m in means.items()},
          "mean over species:", round(np.mean(list(means.values())),3))
    return shares

run_check(6000, 30, "lesion@6000 (expect mean ~0.13):")