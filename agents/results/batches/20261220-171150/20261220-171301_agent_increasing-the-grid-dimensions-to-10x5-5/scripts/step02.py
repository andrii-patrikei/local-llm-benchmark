import numpy as np, som_lab
X, Xz, y = som_lab.load_iris()

def vcvg_mix(Xz, W, y, cols):
    """share of the 100 versicolor+virginica samples whose BMU node also holds a sample of the other of the two species"""
    d2 = som_lab.distances(Xz, W)
    bmu = d2.argmin(axis=1)
    m = np.isin(y, ["versicolor", "virginica"])
    mix = 0
    for n in np.unique(bmu[m]):
        sp = set(y[bmu == n])
        if "versicolor" in sp and "virginica" in sp:
            mix += int((bmu == n).sum())
    return mix / int(m.sum())

rows_list = [(8,5), (10,5)]
seeds = range(10)
out = {}
for r, c in rows_list:
    tes, qes, mixes = [], [], []
    for s in seeds:
        W, _ = som_lab.train_som(Xz, rows=r, cols=c, seed=s)
        res = som_lab.evaluate(Xz, W, y, r, c)
        tes.append(res["te"]); qes.append(res["qe"])
        mixes.append(vcvg_mix(Xz, W, y, c))
    out[(r,c)] = (np.array(tes), np.array(qes), np.array(mixes))
    t,q,m = out[(r,c)]
    print(f"{r}x{c}: TE mean={t.mean():.4f} sd={t.std(ddof=1):.4f} vals={np.round(t,3)}")
    print(f"      QE mean={q.mean():.4f}  vcvg_mix mean={m.mean():.4f} vals={np.round(m,3)}")

t85, t105 = out[(8,5)][0], out[(10,5)][0]
print("diff (10x5 - 8x5) per seed:", np.round(t105 - t85, 3))
print("mean diff:", (t105 - t85).mean(), " n seeds 10x5 TE < 0.0267:", int((t105 < 0.0267).sum()), "/10")
print("8x5 TE < 0.0267:", int((t85 < 0.0267).sum()), "/10")