import som_lab, numpy as np
X, Xz, y = som_lab.load_iris()
seeds = list(range(30))
te_d, te_n, qe_d, qe_n = [], [], [], []
same_te = same_qe = same_pur = same_bmu = 0
for s in seeds:
    Wd, id_ = som_lab.train_som(Xz, seed=s, init="data")
    Wn, idn = som_lab.train_som(Xz, seed=s, init="normal", init_scale=0.05)
    rd = som_lab.evaluate(Xz, Wd, y, 8, 5)
    rn = som_lab.evaluate(Xz, Wn, y, 8, 5)
    te_d.append(rd['te']); te_n.append(rn['te'])
    qe_d.append(rd['qe']); qe_n.append(rn['qe'])
    same_te += rd['te'] == rn['te']; same_qe += rd['qe'] == rn['qe']
    same_pur += rd['purity'] == rn['purity']
    b1 = som_lab.node_species(Xz, Wd, y); b2 = som_lab.node_species(Xz, Wn, y)
    same_bmu += np.array_equal(b1, b2)
te_d = np.array(te_d); te_n = np.array(te_n)
print("30 seeds: identical TE in %d/30, QE in %d/30, purity in %d/30, BMU assignment in %d/30" % (same_te, same_qe, same_pur, same_bmu))
print("mean TE data=%.4f std=%.4f | normal=%.4f std=%.4f | max diff=%.2e" % (te_d.mean(), te_d.std(ddof=1), te_n.mean(), te_n.std(ddof=1), np.abs(te_d-te_n).max()))
print("mean QE data=%.4f normal=%.4f" % (np.mean(qe_d), np.mean(qe_n)))
print("mean TE normal < 0.0267 ?", te_n.mean() < 0.0267)
# seed 42 baseline value for reference
W42,_ = som_lab.train_som(Xz, seed=42, init="data"); r42 = som_lab.evaluate(Xz, W42, y, 8, 5)
print("seed42 TE=%.4f" % r42['te'])
# count of seeds where normal TE < 0.0267 vs data TE < 0.0267
print("seeds with TE<0.0267: data=%d, normal=%d of 30" % ((te_d<0.0267).sum(), (te_n<0.0267).sum()))
