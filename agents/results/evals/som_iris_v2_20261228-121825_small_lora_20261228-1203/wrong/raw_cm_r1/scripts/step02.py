import numpy as np, som_lab
X, Xz, y = som_lab.load_iris()
seeds = np.arange(200)
Ws = som_lab.train_many(Xz, seeds)
Wraw = som_lab.train_many(X, seeds)
r = som_lab.evaluate_many(Xz, Ws, y, 8, 5)
rw = som_lab.evaluate_many(X, Wraw, y, 8, 5)
for k in r:
    print(k, "X", r[k].mean(), "Xz", r[k].mean(), "diff X-Xz", (r[k]-rw[k]).mean(), "se", (r[k]-rw[k]).std(ddof=1)/np.sqrt(len(seeds)))
print("purity higher in X:", (r['purity'] > rw['purity']).mean(), "count", int((r['purity']>rw['purity']).sum()))
print("mean purity X", r['purity'].mean(), "mean purity Xz", rw['purity'].mean())
print("qe X mean", r['qe'].mean(), "qe Xz mean", rw['qe'].mean())
print("te X mean", r['te'].mean(), "te Xz mean", rw['te'].mean())
print("nodes_used X mean", r['nodes_used'].mean(), "Xz", rw['nodes_used'].mean())
