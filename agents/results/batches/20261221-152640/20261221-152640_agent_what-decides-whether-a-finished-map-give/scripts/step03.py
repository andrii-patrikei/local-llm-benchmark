import numpy as np
import som_lab

X, Xz, y = som_lab.load_iris()
is_set = np.array([s == "setosa" for s in y])
Xns = Xz[~is_set]  # 100 non-setosa samples
print("non-setosa count:", len(Xns))

# --- baseline check, seed 42 ---
W, _ = som_lab.train_som(Xz, seed=42)
m = som_lab.evaluate(Xz, W, y, 8, 5)
print("baseline seed42:", {k: (round(v,4) if isinstance(v,float) else v) for k,v in m.items()})

e = np.exp(-0.5)
alphaA = 0.008 / e   # pull 0.008
alphaB = 0.004 / e   # pull 0.004
print("alphaA=%.6f alphaB=%.6f (target 0.01319 / 0.006595)" % (alphaA, alphaB))

def own_setosa_nodes(Xz, W, y):
    """Nodes that win >=1 setosa and no non-setosa sample (judged on all 150)."""
    bm = som_lab.node_species(Xz, W, y)
    own = []
    for k in np.unique(bm):
        if np.all(is_set[bm == k]):
            own.append(k)
    return own, bm

def share_after(Wbase, seed, steps, alpha):
    W2, _ = som_lab.train_som(Xns, rows=8, cols=5, steps=steps,
                              alpha=(alpha, alpha), sigma=(1.0, 1.0),
                              seed=seed, init=Wbase)
    bm = som_lab.node_species(Xz, W2, y)
    return bm

rows_out = []
for seed in range(100, 110):
    W, _ = som_lab.train_som(Xz, seed=seed)
    own, bm_base = own_setosa_nodes(Xz, W, y)
    n_own = len(own)
    res = {}
    for name, steps, a in (("A", 2000, alphaA), ("B", 4000, alphaB), ("C", 2000, alphaB)):
        bm2 = share_after(W, seed, steps, a)
        # of the own nodes, how many still win only setosa (>=1 setosa, 0 others)
        still = 0
        for k in own:
            win = bm2 == k
            if win[is_set].any() and not win[~is_set].any():
                still += 1
        res[name] = still / n_own
    rows_out.append((seed, n_own, res["A"], res["B"], res["C"]))
    print("seed %d  n_own=%d  A=%.3f B=%.3f C=%.3f" % (seed, n_own, res["A"], res["B"], res["C"]))

arr = np.array([[r[2], r[3], r[4]] for r in rows_out])
meanA, meanB, meanC = arr.mean(axis=0)
print("MEAN over 10 seeds: A=%.4f B=%.4f C=%.4f" % (meanA, meanB, meanC))
print("|A-B| mean = %.4f ; per-seed max |A-B| = %.4f" % (abs(meanA-meanB), np.abs(arr[:,0]-arr[:,1]).max()))
print("C-A mean = %.4f ; per-seed min C-A = %.4f" % (meanC-meanA, (arr[:,2]-arr[:,0]).min()))
print("counts: seeds with |A-B|<=0.15: %d/10 ; seeds with C-A>=0.15: %d/10" %
      ((np.abs(arr[:,0]-arr[:,1]) <= 0.15).sum(), ((arr[:,2]-arr[:,0]) >= 0.15).sum()))