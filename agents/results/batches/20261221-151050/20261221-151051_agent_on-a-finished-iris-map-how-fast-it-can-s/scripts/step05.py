import numpy as np, som_lab

X, Xz, y = som_lab.load_iris()
is_set = (y == "setosa")
Xz_ns = Xz[~is_set]
pull = 0.008
alphas = {s: pull / np.exp(-1.0/(2.0*s*s)) for s in (0.7, 1.0, 1.5)}

def node_sets(W):
    assign = som_lab.node_species(Xz, W, y)
    strict, wins_set = set(), set()   # strict: only setosa wins; wins_set: >=1 setosa wins
    maj_set = set()
    for k in range(W.shape[0]):
        lab = y[assign == k]
        if len(lab) == 0: continue
        if np.all(lab == "setosa"):
            strict.add(k); wins_set.add(k); maj_set.add(k)
        elif np.count_nonzero(lab == "setosa") > len(lab)/2:
            maj_set.add(k)
        if np.any(lab == "setosa"):
            wins_set.add(k)
    return strict, wins_set, maj_set

# continuation seeds 200-209 (baseline seeds 100-109 unchanged), strict reading
shares = {s: [] for s in alphas}
for s, a in alphas.items():
    for seed in range(100, 110):
        Wf, _ = som_lab.train_som(Xz, seed=seed)
        own, _, _ = node_sets(Wf)
        Wc, _ = som_lab.train_som(Xz_ns, steps=2000, alpha=(a, a), sigma=(s, s),
                                  seed=200 + (seed - 100), init=Wf)
        own2, _, _ = node_sets(Wc)
        shares[s].append(len(own & own2) / len(own))
m = {s: float(np.mean(v)) for s, v in shares.items()}
print("continuation seeds 200-209, strict reading: means", {s: round(v,4) for s,v in m.items()})
for s1, s2 in ((0.7,1.0),(0.7,1.5),(1.0,1.5)):
    print(f"  |{s1}-{s2}| = {abs(m[s1]-m[s2]):.4f}")

# alternative readings with continuation seed = baseline seed (100-109)
for reading in ("wins_set", "maj_set"):
    res = {s: [] for s in alphas}
    for s, a in alphas.items():
        for seed in range(100, 110):
            Wf, _ = som_lab.train_som(Xz, seed=seed)
            own = node_sets(Wf)[0]
            Wc, _ = som_lab.train_som(Xz_ns, steps=2000, alpha=(a, a), sigma=(s, s),
                                      seed=seed, init=Wf)
            sets = node_sets(Wc)
            ref = sets[1] if reading == "wins_set" else sets[2]
            res[s].append(len(own & ref) / len(own))
    mm = {s: float(np.mean(v)) for s, v in res.items()}
    print(f"reading '{reading}': means", {s: round(v,4) for s,v in mm.items()},
          "max pair diff", round(max(abs(mm[x]-mm[y2]) for x,y2 in ((0.7,1.0),(0.7,1.5),(1.0,1.5))),4))