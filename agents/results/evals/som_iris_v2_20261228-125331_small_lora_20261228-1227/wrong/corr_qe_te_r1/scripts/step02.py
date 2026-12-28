import som_lab, numpy as np
X, Xz, y = som_lab.load_iris()
seeds = list(range(200))
Ws = som_lab.train_many(Xz, seeds)
m = som_lab.evaluate_many(Xz, Ws, y, 8, 5)
qe = m['qe']; te = m['te']
print("n", len(seeds))
print("qe mean", qe.mean(), "std", qe.std(ddof=1), "min", qe.min(), "max", qe.max())
print("te mean", te.mean(), "std", te.std(ddof=1), "min", te.min(), "max", te.max())
print("Pearson r", np.corrcoef(qe, te)[0,1])
print("Spearman rho", np.corrcoef(np.argsort(qe), np.argsort(te))[0,1])
print("QE lower & TE lower count", int(np.sum(qe < te & qe < np.median(qe) & te < np.median(te))))
# share of seeds where lower QE -> lower TE
print("share lower QE->lower TE", np.mean(qe < te))
print("share lower TE->lower QE", np.mean(te < qe))
print("both higher count", int(np.sum(qe>np.median(qe) & te>np.median(te))))
print("both lower count", int(np.sum(qe<np.median(qe) & te<np.median(te))))
# seed 42 position
print("qe[42]", qe[42], "te[42]", te[42])
