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
lowqe = qe < te
print("share lower QE->lower TE", np.mean(lowqe))
print("share lower TE->lower QE", np.mean(te < qe))
print("share both lower (below median)", np.mean(qe < np.median(qe) & te < np.median(te)))
print("share both higher", np.mean(qe > np.median(qe) & te > np.median(te)))
print("share one lower one higher", np.mean((qe < np.median(qe) & te > np.median(te)) | (qe > np.median(qe) & te < np.median(te))))
print("qe[42]", qe[42], "te[42]", te[42])
print("qe median", np.median(qe), "te median", np.median(te))
