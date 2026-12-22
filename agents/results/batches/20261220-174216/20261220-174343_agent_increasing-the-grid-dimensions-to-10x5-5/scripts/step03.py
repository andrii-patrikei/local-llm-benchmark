import numpy as np
from som_lab import load_iris, train_som, distances, topographic_error

X, Xz, y = load_iris()
seeds = list(range(30))
mask = (y=="versicolor")|(y=="virginica")
te8, te10, vv8, vv10, qe8, qe10 = [], [], [], [], [], []
for sd in seeds:
    W8, _ = train_som(Xz, rows=8, cols=5, seed=sd)
    W10, _ = train_som(Xz, rows=10, cols=5, seed=sd)
    d8 = distances(Xz, W8); d10 = distances(Xz, W10)
    te8.append(topographic_error(d8,5)); te10.append(topographic_error(d10,5))
    vv8.append(topographic_error(d8[mask],5)); vv10.append(topographic_error(d10[mask],5))
    qe8.append(np.sqrt(d8.min(1)).mean()); qe10.append(np.sqrt(d10.min(1)).mean())
te8,te10,vv8,vv10,qe8,qe10 = map(np.array,(te8,te10,vv8,vv10,qe8,qe10))
d = te10-te8; dv = vv10-vv8; dq = qe10-qe8
print("30 seeds: TE 8x5 mean %.4f (std %.4f), 10x5 mean %.4f (std %.4f)" % (te8.mean(), te8.std(ddof=1), te10.mean(), te10.std(ddof=1)))
print("paired TE diff mean %.4f std %.4f; 10x5 lower %d, ties %d, higher %d" % (d.mean(), d.std(ddof=1), (d<0).sum(), (d==0).sum(), (d>0).sum()))
print("vv-only TE: 8x5 %.4f, 10x5 %.4f; paired diff mean %.4f; 10x5 lower %d, ties %d, higher %d" % (vv8.mean(), vv10.mean(), dv.mean(), (dv<0).sum(), (dv==0).sum(), (dv>0).sum()))
print("QE: 8x5 %.4f, 10x5 %.4f; 10x5 lower in %d/30" % (qe8.mean(), qe10.mean(), (dq<0).sum()))
# first 10 seeds only, for the literal prediction check
print("seeds 0-9: TE 8x5 %.4f, 10x5 %.4f (baseline seed42 TE 0.0267)" % (te8[:10].mean(), te10[:10].mean()))
