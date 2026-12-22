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

def run(T, nseeds):
    maj = {sp: [] for sp in species}   # majority-held reading
    anysp = {sp: [] for sp in species} # any-sample-held reading
    for seed in range(nseeds):
        a_fix, s_fix = som_lab.schedule(T-1, 10000, (0.5,0.01), (3.0,0.5))
        Wpre = my_train(T, seed)
        own_pre = node_owner(Wpre)
        for sp in species:
            Wp = my_train(T, seed, lesion=sp, lesion_steps=2000, a_fix=a_fix, s_fix=s_fix)
            pa = np.argmin(som_lab.distances(Xz, Wp), axis=1)
            own_post = node_owner(Wp)
            nodes = [k for k,s in own_pre.items() if s==sp]
            if not nodes:
                maj[sp].append(np.nan); anysp[sp].append(np.nan); continue
            maj[sp].append(sum(1 for k in nodes if own_post.get(k)==sp)/len(nodes))
            anysp[sp].append(sum(1 for k in nodes if np.any(y[pa==k]==sp))/len(nodes))
    print(f"T={T}, {nseeds} seeds")
    for sp in species:
        m = np.array(maj[sp]); a = np.array(anysp[sp])
        print(f"  {sp:10s} maj-held: mean={np.nanmean(m):.3f} med={np.nanmedian(m):.3f} "
              f"[{np.nanmin(m):.2f},{np.nanmax(m):.2f}] | any-held: mean={np.nanmean(a):.3f}")
    ms = {sp: np.nanmean(maj[sp]) for sp in species}
    print(f"  ordering (maj): " + " > ".join(sorted(species, key=lambda s: -ms[s])))
    print(f"  ratio setosa/versicolor = {ms['setosa']/ms['versicolor']:.2f}")
    return ms

for T in (6000, 7000, 8000):
    run(T, 20)