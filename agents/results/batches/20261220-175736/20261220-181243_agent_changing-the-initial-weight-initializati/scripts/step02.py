import som_lab, numpy as np
X, Xz, y = som_lab.load_iris()
seeds = list(range(10))
te_d, te_n, qe_d, qe_n = [], [], [], []
ident = True
for s in seeds:
    Wd, _ = som_lab.train_som(Xz, seed=s, init="data")
    Wn, _ = som_lab.train_som(Xz, seed=s, init="normal", init_scale=0.05)
    rd = som_lab.evaluate(Xz, Wd, y, 8, 5)
    rn = som_lab.evaluate(Xz, Wn, y, 8, 5)
    ident &= np.array_equal(Wd, Wn)
    te_d.append(rd['te']); te_n.append(rn['te'])
    qe_d.append(rd['qe']); qe_n.append(rn['qe'])
    print("seed %d  data: QE=%.4f TE=%.4f | normal: QE=%.4f TE=%.4f" % (s, qe_d[-1], te_d[-1], qe_n[-1], te_n[-1]))
print("weights bit-identical per seed (all 10):", ident)
te_d = np.array(te_d); te_n = np.array(te_n)
print("mean TE data=%.4f normal=%.4f ; std data=%.4f normal=%.4f" % (te_d.mean(), te_n.mean(), te_d.std(ddof=1), te_n.std(ddof=1)))
print("mean TE normal < 0.0267 ?", te_n.mean() < 0.0267)
print("mean QE data=%.4f normal=%.4f" % (np.mean(qe_d), np.mean(qe_n)))
