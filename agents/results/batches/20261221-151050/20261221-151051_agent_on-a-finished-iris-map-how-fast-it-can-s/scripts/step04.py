import numpy as np, som_lab

X, Xz, y = som_lab.load_iris()
is_set = (y == "setosa")
Xz_ns = Xz[~is_set]           # 100 non-setosa flowers
print("non-setosa count:", len(Xz_ns))

pull = 0.008
sigmas = [0.7, 1.0, 1.5]
alphas = {s: pull / np.exp(-1.0 / (2.0 * s * s)) for s in sigmas}
print("alphas:", {s: round(a, 6) for s, a in alphas.items()})
# sanity: pull check
for s, a in alphas.items():
    print(f"sigma {s}: alpha*exp(-1/(2s^2)) = {a*np.exp(-1/(2*s*s)):.6f}")

def setosa_only_nodes(W):
    assign = som_lab.node_species(Xz, W, y)   # BMU per sample, all 150
    out = []
    for k in range(W.shape[0]):
        lab = y[assign == k]
        if len(lab) and np.all(lab == "setosa"):
            out.append(k)
    return out, assign

seeds = range(100, 110)
res = {}
for s in sigmas:
    shares = []
    n_own = []
    for seed in seeds:
        W0f, _ = som_lab.train_som(Xz, seed=seed)               # baseline map, finished
        own, _ = setosa_only_nodes(W0f)
        Wc, _ = som_lab.train_som(Xz_ns, steps=2000, alpha=(alphas[s], alphas[s]),
                                  sigma=(s, s), seed=seed, init=W0f)  # continue
        own2, _ = setosa_only_nodes(Wc)
        if len(own) == 0:
            shares.append(np.nan)
        else:
            shares.append(len(set(own) & set(own2)) / len(own))
        n_own.append(len(own))
    res[s] = np.array(shares, dtype=float)
    print(f"sigma {s}: per-seed shares {[round(v,3) for v in shares]}, mean {np.nanmean(res[s]):.4f}, n_own {n_own}")

means = {s: np.nanmean(res[s]) for s in sigmas}
print("means:", {s: round(means[s], 4) for s in sigmas})
for i, s1 in enumerate(sigmas):
    for s2 in sigmas[i+1:]:
        print(f"|mean({s1}) - mean({s2})| = {abs(means[s1]-means[s2]):.4f}  (threshold 0.15)")