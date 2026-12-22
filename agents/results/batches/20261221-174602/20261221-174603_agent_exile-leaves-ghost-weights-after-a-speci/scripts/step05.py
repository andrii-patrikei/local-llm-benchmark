import numpy as np, som_lab

X, Xz, y = som_lab.load_iris()
n, p = Xz.shape
rows, cols = 8, 5
steps, lesion = 10000, 8000
alpha, sigma = (0.5, 0.01), (3.0, 0.5)
SP = ["setosa", "versicolor", "virginica"]
keep = np.array([s != "versicolor" for s in y])          # versicolor removed
cent = np.array([Xz[y == s].mean(axis=0) for s in SP])   # species centroids in z-space

def lesion_train(seed, keep_mask, record_at=None):
    rng = np.random.default_rng(seed)
    init_rows = rng.integers(0, n, size=rows*cols)
    sample_idx = rng.integers(0, n, size=steps)
    W = Xz[init_rows].astype(float)
    r = np.repeat(np.arange(rows), cols).astype(float)
    c = np.tile(np.arange(cols), rows).astype(float)
    a_c, s_c = som_lab.schedule(lesion, steps, alpha, sigma)
    snap = {}
    for t in range(steps):
        if t < lesion:
            a, s = som_lab.schedule(t, steps, alpha, sigma)
            i = sample_idx[t]
        else:
            a, s = a_c, s_c
            i = rng.integers(0, n)
            while not keep_mask[i]:
                i = rng.integers(0, n)
        x = Xz[i]
        d2 = ((W - x)**2).sum(axis=1)
        bmu = int(np.argmin(d2))
        dr = r - bmu//cols; dc = c - bmu % cols
        h = np.exp(-(dr**2 + dc**2)/(2.0*s**2))
        W += a * h[:, None] * (x - W)
        if record_at is not None and t+1 == record_at:
            snap[record_at] = W.copy()
    return W, snap, (a_c, s_c)

# sanity: first 8000 steps of lesion run == baseline map at 8000 steps?
Wl, snap, acs = lesion_train(42, keep, record_at=8000)
# independent 8000-step baseline-schedule run (same draws order)
rng = np.random.default_rng(42)
ir = rng.integers(0, n, size=rows*cols); si = rng.integers(0, n, size=steps)
W = Xz[ir].astype(float)
r = np.repeat(np.arange(rows), cols).astype(float); c = np.tile(np.arange(cols), rows).astype(float)
for t in range(8000):
    a, s = som_lab.schedule(t, steps, alpha, sigma)
    x = Xz[si[t]]; d2 = ((W-x)**2).sum(axis=1); bmu = int(np.argmin(d2))
    dr = r - bmu//cols; dc = c - bmu % cols
    h = np.exp(-(dr**2+dc**2)/(2.0*s**2)); W += a*h[:,None]*(x-W)
print("lesion schedule at step 8000:", tuple(round(v,4) for v in acs))
print("first 8000 steps identical to baseline:", np.array_equal(W, snap[8000]))

# centroids distances helper
def closer_to_versicolor(W):
    d = np.linalg.norm(W[:, None, :] - cent[None, :, :], axis=2)  # (nodes,3)
    return d.argmin(axis=1) == 1, d

res = []
for seed in range(20):
    Wb = som_lab.train_som(Xz, seed=seed)[0]
    assign_b = np.argmin(som_lab.distances(Xz, Wb), axis=1)
    Wl, _, _ = lesion_train(seed, keep)
    assign_l = np.argmin(som_lab.distances(Xz, Wl), axis=1)
    used_l_rest = set(assign_l[keep].tolist())          # nodes used by the 100 remaining samples
    used_l_all  = set(assign_l.tolist())
    # strict: every baseline sample on the node is versicolor
    vo_strict = [k for k in range(rows*cols) if (assign_b == k).any() and np.all(y[assign_b == k] == "versicolor")]
    # majority variant
    vo_maj = []
    for k in range(rows*cols):
        m = assign_b == k
        if m.any():
            cnt = {s: int((y[m] == s).sum()) for s in SP}
            if max(cnt.values()) == cnt["versicolor"] and cnt["versicolor"] > 0:
                vo_maj.append(k)
    cv, d = closer_to_versicolor(Wl)
    cv_base, _ = closer_to_versicolor(Wb)
    rec = dict(seed=seed, n_strict=len(vo_strict), n_maj=len(vo_maj),
               surv_strict=sum(1 for k in vo_strict if k in used_l_rest),
               surv_strict_all=sum(1 for k in vo_strict if k in used_l_all),
               surv_maj=sum(1 for k in vo_maj if k in used_l_rest),
               frac_surv=np.mean([cv[k] for k in vo_strict if k in used_l_rest]) if any(k in used_l_rest for k in vo_strict) else np.nan,
               frac_base_vo=np.mean([cv_base[k] for k in vo_strict]) if vo_strict else np.nan,
               frac_all_nodes=np.mean(cv), frac_used_rest=np.mean([cv[k] for k in used_l_rest]))
    res.append(rec)

import collections
print("\nper seed (strict definition):")
for r_ in res:
    print(r_["seed"], "vo=", r_["n_strict"], "surv=", r_["surv_strict"], "frac=%.2f" % r_["frac_surv"],
          "| base_vo_frac=%.2f" % r_["frac_base_vo"], "allnodes=%.2f" % r_["frac_all_nodes"])
tot_vo = sum(r_["n_strict"] for r_ in res); tot_surv = sum(r_["surv_strict"] for r_ in res)
frac_surv = sum(r_["frac_surv"]*r_["surv_strict"] for r_ in res)/tot_surv
print("\nPOOLED strict: total vo nodes", tot_vo, "total surviving", tot_surv, "pooled frac closer to versicolor %.3f" % frac_surv)
print("seeds with frac>=0.5:", sum(1 for r_ in res if r_["frac_surv"] >= 0.5), "/20")
print("mean frac_base_vo (pre-lesion) %.3f  mean frac over all 40 nodes %.3f  mean frac over used-rest nodes %.3f"
      % (np.mean([r_["frac_base_vo"] for r_ in res]), np.mean([r_["frac_all_nodes"] for r_ in res]), np.mean([r_["frac_used_rest"] for r_ in res])))