import som_lab, numpy as np
X, Xz, y = som_lab.load_iris()

seeds = list(range(1, 11))  # 10 seeds, more than the required 5/6
base_te, new_te, base_qe, new_qe = [], [], [], []
for sd in seeds:
    W1, _ = som_lab.train_som(Xz, alpha=(0.5, 0.01), seed=sd)
    m1 = som_lab.evaluate(Xz, W1, y, 8, 5)
    W2, _ = som_lab.train_som(Xz, alpha=(0.7, 0.01), seed=sd)
    m2 = som_lab.evaluate(Xz, W2, y, 8, 5)
    base_te.append(m1['te']); new_te.append(m2['te'])
    base_qe.append(m1['qe']); new_qe.append(m2['qe'])
    print("seed %2d  TE %.4f -> %.4f   QE %.4f -> %.4f" % (sd, m1['te'], m2['te'], m1['qe'], m2['qe']))

base_te = np.array(base_te); new_te = np.array(new_te)
print("mean TE: alpha0.5 = %.4f  alpha0.7 = %.4f  diff = %+.4f" % (base_te.mean(), new_te.mean(), new_te.mean()-base_te.mean()))
print("sd across seeds: %.4f / %.4f" % (base_te.std(ddof=1), new_te.std(ddof=1)))
print("seeds where TE increased: %d/10, decreased: %d/10, tied: %d/10" % ((new_te>base_te).sum(), (new_te<base_te).sum(), (new_te==base_te).sum()))
print("mean QE: %.4f -> %.4f" % (np.mean(base_qe), np.mean(new_qe)))
# first 6 seeds (as in prediction) and seed 42
print("first 6 seeds mean TE: %.4f -> %.4f" % (base_te[:6].mean(), new_te[:6].mean()))
Wb,_ = som_lab.train_som(Xz, alpha=(0.7,0.01), seed=42)
mb = som_lab.evaluate(Xz, Wb, y, 8, 5)
print("seed42 alpha0.7: TE=%.4f QE=%.4f" % (mb['te'], mb['qe']))