import som_lab, numpy as np

X, Xz, y = som_lab.load_iris()
is_set = (y == "setosa")
Xz_ns = Xz[~is_set]

def setosa_only_nodes(d2_assign):
    # nodes that win >=1 setosa and zero non-setosa
    nodes = set()
    for sp in ("versicolor", "virginica"):
        nodes |= set(d2_assign[~is_set & (y == sp)].tolist())
    set_nodes = set(d2_assign[is_set].tolist())
    return sorted(set_nodes - nodes)

seeds = range(100, 110)
sigmas = [0.7, 1.0, 1.5]
target = 0.0125
results = {}
n_setnodes = {}
for seed in seeds:
    W, _ = som_lab.train_som(Xz, seed=seed)
    d2 = som_lab.distances(Xz, W)
    assign = np.argmin(d2, axis=1)
    base_nodes = setosa_only_nodes(assign)
    n_setnodes[seed] = len(base_nodes)
    for s in sigmas:
        a = target / s**3
        W2, _ = som_lab.train_som(Xz_ns, rows=8, cols=5, steps=2000,
                                  alpha=(a, a), sigma=(s, s), seed=seed, init=W)
        d2b = som_lab.distances(Xz, W2)
        assign2 = np.argmin(d2b, axis=1)
        after = setosa_only_nodes(assign2)
        keep = len(set(base_nodes) & set(after))
        share = keep / len(base_nodes)
        results[(s, seed)] = share
        if seed == 100:
            ev = som_lab.evaluate(Xz, W2, y, 8, 5)
            print(f"seed100 sigma={s} alpha={a:.6f}: QE={ev['qe']:.4f} TE={ev['te']:.4f} share={share:.3f} (base nodes {len(base_nodes)})")

print("\nn setosa-only nodes per seed:", [n_setnodes[s] for s in seeds])
means = {}
for s in sigmas:
    shares = [results[(s, seed)] for seed in seeds]
    means[s] = np.mean(shares)
    print(f"sigma={s}: shares per seed {[round(v,3) for v in shares]} mean={means[s]:.4f} std={np.std(shares):.4f}")

diffs = [abs(means[a]-means[b]) for a in sigmas for b in sigmas if a < b]
print("pairwise |diff| of means:", [round(d,4) for d in diffs])
print("max pairwise diff:", round(max(diffs),4), "-> <0.15?", max(diffs) < 0.15)
print("all means in [0.3,0.7]?", all(0.3 <= means[s] <= 0.7 for s in sigmas))