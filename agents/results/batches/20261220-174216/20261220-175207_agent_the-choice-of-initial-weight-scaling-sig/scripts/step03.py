import numpy as np, som_lab
X, Xz, y = som_lab.load_iris()
seeds = list(range(42, 52))
# weight diff magnitude for one non-identical seed
Wd, _ = som_lab.train_som(Xz, seed=44, init="data")
Wn, _ = som_lab.train_som(Xz, seed=44, init="normal")
print("seed44 max |Wd-Wn| =", np.abs(Wd-Wn).max())
# purity check across seeds
p_d, p_n = [], []
for s in seeds:
    Wd, _ = som_lab.train_som(Xz, seed=s, init="data")
    Wn, _ = som_lab.train_som(Xz, seed=s, init="normal")
    p_d.append(som_lab.evaluate(Xz, Wd, y, 8, 5)['purity'])
    p_n.append(som_lab.evaluate(Xz, Wn, y, 8, 5)['purity'])
print("purity identical:", p_d == p_n, "mean", np.mean(p_d))
# does init_scale matter at 10k steps?
for sc in [0.1, 0.3, 1.0]:
    nus = []
    for s in seeds:
        W, _ = som_lab.train_som(Xz, seed=s, init="normal", init_scale=sc)
        nus.append(som_lab.evaluate(Xz, W, y, 8, 5)['nodes_used'])
    print(f"init_scale {sc}: nodes_used {nus} mean {np.mean(nus)}")