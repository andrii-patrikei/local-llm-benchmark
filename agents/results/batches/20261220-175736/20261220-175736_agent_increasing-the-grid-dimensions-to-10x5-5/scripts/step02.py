import som_lab, numpy as np
X, Xz, y = som_lab.load_iris()
res = {}
for (rows, cols) in [(8,5),(10,5)]:
    tes, qes, pus = [], [], []
    for s in range(10):
        W, info = som_lab.train_som(Xz, rows=rows, cols=cols, steps=10000, seed=s)
        ev = som_lab.evaluate(Xz, W, y, rows, cols)
        tes.append(ev['te']); qes.append(ev['qe']); pus.append(ev['purity'])
    res[(rows,cols)] = (tes, qes, pus)
    print(f"{rows}x{cols}: TE mean={np.mean(tes):.4f} min={min(tes):.4f} max={max(tes):.4f}")
    print("  per-seed TE:", np.round(tes,4).tolist())
    print("  QE mean=%.4f  purity mean=%.4f" % (np.mean(qes), np.mean(pus)))
d = np.array(res[(10,5)][0]) - np.array(res[(8,5)][0])
print("TE diff (10x5 - 8x5) per seed:", np.round(d,4).tolist())
print("mean diff=%.4f  #lower=%d  #higher=%d  #equal=%d" % (d.mean(), (d<0).sum(), (d>0).sum(), (d==0).sum()))
print("10x5 mean TE < 0.0267 ?", np.mean(res[(10,5)][0]) < 0.0267)