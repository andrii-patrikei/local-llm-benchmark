import som_lab, numpy as np
X, Xz, y = som_lab.load_iris()
seeds = list(range(200, 300))
res_raw = som_lab.evaluate_many(X, som_lab.train_many(X, seeds), y, 8, 5)
res_z = som_lab.evaluate_many(Xz, som_lab.train_many(Xz, seeds), y, 8, 5)
d = res_z['purity'] - res_raw['purity']
print("seeds 200-299 purity raw %.6f z %.6f diff mean %.6f se %.6f higher=%d lower=%d" % (res_raw['purity'].mean(), res_z['purity'].mean(), d.mean(), d.std(ddof=1)/np.sqrt(len(d)), (d>0).sum(), (d<0).sum()))
