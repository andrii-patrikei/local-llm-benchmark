import numpy as np, som_lab
X, Xz, y = som_lab.load_iris()
mask = np.isin(y, ["versicolor", "virginica"])

def stats(r, c, s):
    W, _ = som_lab.train_som(Xz, rows=r, cols=c, seed=s)
    res = som_lab.evaluate(Xz, W, y, r, c)
    d2 = som_lab.distances(Xz, W)
    bmu = d2.argmin(axis=1)
    # restricted TE: 1st & 2nd best node not neighbours, among vc/vg samples
    order = np.argsort(d2, axis=1)
    nb = lambda k: (abs(k//c - order[k,0]//c) <= 1 and abs(k%c - order[k,0]%c) <= 1)
    # proper: for sample i, nodes b1=order[i,0], b2=order[i,1]; neighbour check
    def te_sub(rowsel):
        bad = 0
        for i in np.where(rowsel)[0]:
            b1, b2 = order[i,0], order[i,1]
            if not (abs(b1//c - b2//c) <= 1 and abs(b1%c - b2%c) <= 1):
                bad += 1
        return bad / len(np.where(rowsel)[0])
    mix = 0
    for n in np.unique(bmu[mask]):
        sp = set(y[bmu == n])
        if "versicolor" in sp and "virginica" in sp:
            mix += int((bmu == n).sum())
    return res["qe"], res["te"], te_sub(mask), mix/100, te_sub(~mask)

seeds = range(20)
res = {}
for r, c in [(8,5),(10,5)]:
    arr = np.array([stats(r,c,s) for s in seeds])
    res[(r,c)] = arr
    print(f"{r}x{c} (20 seeds): QE={arr[:,0].mean():.4f} TE={arr[:,1].mean():.4f} "
          f"TE_vcvg={arr[:,2].mean():.4f} vcvg_mix={arr[:,3].mean():.4f} TE_setosa={arr[:,4].mean():.4f}")
    print("   TE vals:", np.round(arr[:,1],3))

a85, a105 = res[(8,5)], res[(10,5)]
for j, name in [(1,"TE"), (2,"TE_vcvg"), (3,"vcvg_mix"), (0,"QE")]:
    d = a105[:,j] - a85[:,j]
    print(f"{name}: mean diff (10x5-8x5)={d.mean():+.4f} sd={d.std(ddof=1):.4f} neg={int((d<0).sum())}/20 pos={int((d>0).sum())}/20")
print("10x5 TE<0.0267:", int((a105[:,1]<0.0267).sum()), "/20 ; 8x5 TE<0.0267:", int((a85[:,1]<0.0267).sum()), "/20")