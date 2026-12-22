import numpy as np, som_lab

X, Xz, y = som_lab.load_iris()
ROWS, COLS = 8, 5

def masks(used, rows, cols):
    edgeA = np.zeros(rows*cols, bool); interior = np.zeros(rows*cols, bool)
    edgeB = np.zeros(rows*cols, bool)
    for k in range(rows*cols):
        if not used[k]: continue
        r, c = divmod(k, cols)
        nb = []
        if r > 0: nb.append(k-cols)
        if r < rows-1: nb.append(k+cols)
        if c > 0: nb.append(k-1)
        if c < cols-1: nb.append(k+1)
        has_unused = any(not used[n] for n in nb)
        on_border = (r==0 or r==rows-1 or c==0 or c==cols-1)
        edgeA[k] = has_unused; edgeB[k] = has_unused or on_border; interior[k] = not has_unused
    return edgeA, edgeB, interior

rows_out = []
for seed in range(30):
    W, info = som_lab.train_som(Xz, rows=ROWS, cols=COLS, steps=10000, seed=seed)
    d2 = som_lab.distances(Xz, W)
    used = np.zeros(ROWS*COLS, bool); used[np.unique(np.argmin(d2, axis=1))] = True
    eA, eB, iM = masks(used, ROWS, COLS)
    disp = np.linalg.norm(W - info["W0"], axis=1)
    top10 = np.argsort(disp)[:10]
    nu = int(used.sum())
    baseA, baseB, baseI = eA.sum()/nu, eB.sum()/nu, iM.sum()/nu
    tA, tB, tI = eA[top10].mean(), eB[top10].mean(), iM[top10].mean()
    # displacement of edge vs interior used nodes (paired within seed)
    d_edge = disp[eA & used].mean() if (eA & used).any() else np.nan
    d_int = disp[iM & used].mean() if (iM & used).any() else np.nan
    rows_out.append((seed, baseA, tA, baseB, tB, baseI, tI, d_edge, d_int))

print("seed baseA topA baseB topB baseI topI disp_edge disp_int")
for r in rows_out:
    print(f"{r[0]:2d} {r[1]:.3f} {r[2]:.2f} {r[3]:.3f} {r[4]:.2f} {r[5]:.3f} {r[6]:.2f} {r[7]:.3f} {r[8]:.3f}")

tA = np.array([r[2] for r in rows_out]); bA = np.array([r[1] for r in rows_out])
tB = np.array([r[4] for r in rows_out]); bB = np.array([r[3] for r in rows_out])
de = np.array([r[7] for r in rows_out]); di = np.array([r[8] for r in rows_out])
print("30 seeds: topA mean", round(tA.mean(),3), "baseA mean", round(bA.mean(),3),
      "seeds topA>0.5:", int((tA>0.5).sum()), "topA>baseA:", int((tA>bA).sum()))
print("30 seeds: topB mean", round(tB.mean(),3), "baseB mean", round(bB.mean(),3),
      "seeds topB>baseB:", int((tB>bB).sum()))
print("disp edge mean", round(np.nanmean(de),3), "disp interior mean", round(np.nanmean(di),3),
      "seeds edge<interior:", int(np.nansum(de<di)), "/30")
# permutation-style check: rank of displacement among used nodes, edge vs interior
print("mean diff topA-baseA:", round((tA-bA).mean(),3), "sd:", round((tA-bA).std(),3))
