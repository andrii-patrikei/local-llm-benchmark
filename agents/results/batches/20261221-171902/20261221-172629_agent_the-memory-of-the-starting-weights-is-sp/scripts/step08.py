import numpy as np, som_lab

X, Xz, y = som_lab.load_iris()
ROWS, COLS = 8, 5

def masks(used, rows, cols):
    eA = np.zeros(rows*cols, bool); eB = np.zeros(rows*cols, bool); iM = np.zeros(rows*cols, bool)
    for k in range(rows*cols):
        if not used[k]: continue
        r, c = divmod(k, cols)
        nb = []
        if r > 0: nb.append(k-cols)
        if r < rows-1: nb.append(k+cols)
        if c > 0: nb.append(k-1)
        if c < cols-1: nb.append(k+1)
        hu = any(not used[n] for n in nb)
        eA[k] = hu; eB[k] = hu or (r in (0, rows-1) or c in (0, cols-1)); iM[k] = not hu
    return eA, eB, iM

rng = np.random.default_rng(7)
acc = {k: [] for k in ["tA","bA","tB","bB","tI","bI","clust","clust_rand","dist_top","dist_rand"]}
grids_shown = 0
for seed in range(30):
    W, info = som_lab.train_som(Xz, rows=ROWS, cols=COLS, steps=10000, seed=seed)
    d2 = som_lab.distances(Xz, W)
    used = np.zeros(ROWS*COLS, bool); used[np.unique(np.argmin(d2, axis=1))] = True
    eA, eB, iM = masks(used, ROWS, COLS)
    disp = np.linalg.norm(W - info["W0"], axis=1)
    top10 = np.argsort(disp)[:10]
    nu = int(used.sum())
    acc["tA"].append(eA[top10].mean()); acc["bA"].append(eA.sum()/nu)
    acc["tB"].append(eB[top10].mean()); acc["bB"].append(eB.sum()/nu)
    acc["tI"].append(iM[top10].mean()); acc["bI"].append(iM.sum()/nu)
    # spatial clustering: adjacent 4-pairs among top-10 used nodes vs random 10 used nodes
    def adj_pairs(nodes):
        nodes = set(nodes.tolist())
        p = 0
        for k in nodes:
            r, c = divmod(k, COLS)
            if c+1 < COLS and k+1 in nodes: p += 1
            if r+1 < ROWS and k+COLS in nodes: p += 1
        return p
    tu = [k for k in top10 if used[k]]
    acc["clust"].append(adj_pairs(tu))
    rand_pairs = []
    for _ in range(200):
        rs = rng.choice(np.flatnonzero(used), size=min(10, nu), replace=False)
        rand_pairs.append(adj_pairs(rs))
    acc["clust_rand"].append(np.mean(rand_pairs))
    # distance to centroid of used-region weights
    cent = W[used].mean(axis=0)
    dw = np.linalg.norm(W - cent, axis=1)
    acc["dist_top"].append(dw[top10].mean())
    acc["dist_rand"].append(dw[used].mean())
    # print grids for first 3 seeds
    if grids_shown < 3:
        grids_shown += 1
        print(f"seed {seed}: used map (U=used, .=unused, S=top10 stationary used node):")
        for r in range(ROWS):
            line = ""
            for c in range(COLS):
                k = r*COLS+c
                if not used[k]: line += "."
                elif k in top10: line += "S"
                else: line += "U"
            print("  " + line)

for name in ["tA","bA","tB","bB","tI","bI"]:
    a = np.array(acc[name]); print(f"{name}: mean={a.mean():.3f} min={a.min():.2f} max={a.max():.2f}")
tA=np.array(acc["tA"]); bA=np.array(acc["bA"]); tB=np.array(acc["tB"]); bB=np.array(acc["bB"])
tI=np.array(acc["tI"]); bI=np.array(acc["bI"])
print("30 seeds: topA>0.5:", int((tA>0.5).sum()), "topB>0.5:", int((tB>0.5).sum()), "topI>0.5:", int((tI>0.5).sum()))
print("30 seeds: topA>baseA:", int((tA>bA).sum()), "topB>baseB:", int((tB>bB).sum()), "topI>baseI:", int((tI>bI).sum()))
print("interior: topI mean", round(tI.mean(),3), "baseI mean", round(bI.mean(),3), "diff mean", round((tI-bI).mean(),3), "sd", round((tI-bI).std(),3))
cl=np.array(acc["clust"]); clr=np.array(acc["clust_rand"])
print("adjacent pairs among top10: mean", round(cl.mean(),2), "vs random-used mean", round(clr.mean(),2), "seeds above random:", int((cl>clr).sum()), "/30")
dt=np.array(acc["dist_top"]); dr=np.array(acc["dist_rand"])
print("dist to used-centroid: top10 mean", round(dt.mean(),3), "all-used mean", round(dr.mean(),3), "seeds top10 farther:", int((dt>dr).sum()), "/30")
