import som_lab, numpy as np
X, Xz, y = som_lab.load_iris()
tes8, tes10 = [], []
for s in range(20):
    W8, _ = som_lab.train_som(Xz, rows=8, cols=5, steps=10000, seed=s)
    W10, _ = som_lab.train_som(Xz, rows=10, cols=5, steps=10000, seed=s)
    tes8.append(som_lab.evaluate(Xz, W8, y, 8, 5)['te'])
    tes10.append(som_lab.evaluate(Xz, W10, y, 10, 5)['te'])
d = np.array(tes10) - np.array(tes8)
print("seeds 0-19: mean TE 8x5=%.4f  10x5=%.4f" % (np.mean(tes8), np.mean(tes10)))
print("mean diff=%.4f  spread(per-seed diff std)=%.4f" % (d.mean(), d.std()))
print("#10x5 lower=%d  higher=%d  equal=%d" % ((d<0).sum(), (d>0).sum(), (d==0).sum()))
print("seeds0-9 10x5 mean TE=%.4f" % np.mean(tes10[:10]))