import numpy as np, som_lab
exec(open("scripts/step07.py").read().split("run_check(6000")[0])  # reuse defs (my_train, node_owner)

species = ["setosa","versicolor","virginica"]

def ownership_variants(Wpre):
    assign = np.argmin(som_lab.distances(Xz, Wpre), axis=1)
    maj, used = {}, set()
    for node in np.unique(assign):
        sps = y[assign == node]
        vals, counts = np.unique(sps, return_counts=True)
        maj[node] = species[int(np.argmax(counts))]
        used.add(node)
    anysp = {sp: set(np.unique(assign[y == sp]).tolist()) for sp in species}
    pure = {sp: {k for k in used if all(y[assign==k]==sp)} for sp in species}
    return maj, anysp, pure, used

def run_variants(T, nseeds, label):
    res = {v: {sp: [] for sp in species} for v in ["V1","V2","V3","V4"]}
    for seed in range(nseeds):
        a_fix, s_fix = som_lab.schedule(T-1, 10000, (0.5,0.01), (3.0,0.5))
        Wpre = my_train(T, seed)
        maj, anysp, pure, used = ownership_variants(Wpre)
        posts = {}
        for sp in species:
            Wp = my_train(T, seed, lesion=sp, lesion_steps=2000, a_fix=a_fix, s_fix=s_fix)
            posts[sp] = np.argmin(som_lab.distances(Xz, Wp), axis=1)
        for sp in species:
            pa = posts[sp]
            pmaj = {}
            for node in np.unique(pa):
                vals, counts = np.unique(y[pa==node], return_counts=True)
                pmaj[node] = species[int(np.argmax(counts))]
            # V1: majority-owned pre, majority-held post
            nodes = [k for k,s in maj.items() if s==sp]
            res["V1"][sp].append(sum(1 for k in nodes if pmaj.get(k)==sp)/len(nodes) if nodes else np.nan)
            # V2: any-sample-owned pre, majority-held post
            nodes = sorted(anysp[sp])
            res["V2"][sp].append(sum(1 for k in nodes if pmaj.get(k)==sp)/len(nodes) if nodes else np.nan)
            # V3: majority-owned pre, still-used-by-species post
            nodes = [k for k,s in maj.items() if s==sp]
            res["V3"][sp].append(sum(1 for k in nodes if (pa==k).any() and np.any(y[pa==k]==sp))/len(nodes) if nodes else np.nan)
            # V4: pure-owned pre, majority-held post
            nodes = sorted(pure[sp])
            res["V4"][sp].append(sum(1 for k in nodes if pmaj.get(k)==sp)/len(nodes) if nodes else np.nan)
    print(label)
    for v in res:
        ms = {sp: np.nanmean(res[v][sp]) for sp in species}
        nn = {sp: int(np.isnan(res[v][sp]).sum()) for sp in species}
        print(f"  {v}: " + " ".join(f"{sp[:4]}={ms[sp]:.3f}(nan {nn[sp]})" for sp in species) +
              f"  mean3={np.nanmean([ms[sp] for sp in species]):.3f}")

run_variants(6000, 30, "T=6000, 30 seeds (target mean3 ~0.13):")