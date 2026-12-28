import som_lab, numpy as np
X, Xz, y = som_lab.load_iris()
seeds = list(range(200))
Ws_raw = som_lab.train_many(X, seeds)
res_raw = som_lab.evaluate_many(X, Ws_raw, y, 8, 5)
Ws_z = som_lab.train_many(Xz, seeds)
res_z = som_lab.evaluate_many(Xz, Ws_z, y, 8, 5)
for k in res_raw:
    print(k, "raw mean %.6f sd %.6f | z mean %.6f sd %.6f" % (res_raw[k].mean(), res_raw[k].std(ddof=1), res_z[k].mean(), res_z[k].std(ddof=1)))
d = res_z['purity'] - res_raw['purity']
print("purity diff z - raw: mean %.6f se %.6f n_higher=%d n_lower=%d n_equal=%d" % (d.mean(), d.std(ddof=1)/np.sqrt(len(d)), (d>0).sum(), (d<0).sum(), (d==0).sum()))
print("raw purity mean %.6f z purity mean %.6f" % (res_raw['purity'].mean(), res_z['purity'].mean()))
print("raw QE mean %.6f z QE mean %.6f" % (res_raw['qe'].mean(), res_z['qe'].mean()))
print("raw TE mean %.6f z TE mean %.6f" % (res_raw['te'].mean(), res_z['te'].mean()))
print("raw nodes_used mean %.2f z nodes_used mean %.2f" % (res_raw['nodes_used'].mean(), res_z['nodes_used'].mean()))
