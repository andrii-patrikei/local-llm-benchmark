import numpy as np, som_lab as sl
X, Xz, y = sl.load_iris()
seeds = list(range(200))
Ws8 = sl.train_many(Xz, seeds, rows=8, cols=5)
ev8 = sl.evaluate_many(Xz, Ws8, y, 8, 5)
Ws10 = sl.train_many(Xz, seeds, rows=10, cols=10)
ev10 = sl.evaluate_many(Xz, Ws10, y, 10, 10)
for k in ['qe','te','nodes_used','nodes_total','purity']:
    print(k, "8x5 mean", ev8[k].mean(), "10x10 mean", ev10[k].mean())
d = ev10['qe']-ev8['qe']; d_te=ev10['te']-ev8['te']; d_nu=ev10['nodes_used']-ev8['nodes_used']
print("QE diff mean/std", d.mean(), d.std(ddof=1), "frac 10x lower", np.mean(d<0))
print("nodes_used diff mean/std", d_nu.mean(), d_nu.std(ddof=1), "frac 10x higher", np.mean(d_nu>0))
print("share 10x higher", np.mean(d_nu>0), "share 10x lower", np.mean(d<0))
print("TE diff mean/std", d_te.mean(), d_te.std(ddof=1))
print("purity diff mean/std", (ev10['purity']-ev8['purity']).mean(), (ev10['purity']-ev8['purity']).std(ddof=1))
# also second seed range?
print("n seeds", len(seeds))
