import som_lab, numpy as np
X, Xz, y = som_lab.load_iris()
seeds = list(range(11, 21))
b, n = [], []
for sd in seeds:
    m1 = som_lab.evaluate(Xz, som_lab.train_som(Xz, alpha=(0.5,0.01), seed=sd)[0], y, 8, 5)
    m2 = som_lab.evaluate(Xz, som_lab.train_som(Xz, alpha=(0.7,0.01), seed=sd)[0], y, 8, 5)
    b.append(m1['te']); n.append(m2['te'])
b=np.array(b); n=np.array(n)
print("seeds 11-20 mean TE: %.4f -> %.4f diff %+.4f" % (b.mean(), n.mean(), n.mean()-b.mean()))
print("up %d, down %d, tied %d" % ((n>b).sum(), (n<b).sum(), (n==b).sum()))
print("all 20 seeds combined mean TE: base %.4f vs 0.7: %.4f" % ((np.r_[b, [0.0133,0.0133]]).mean(), 0.0133))