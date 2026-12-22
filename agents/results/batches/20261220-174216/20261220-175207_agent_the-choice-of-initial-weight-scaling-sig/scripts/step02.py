import numpy as np, som_lab
X, Xz, y = som_lab.load_iris()
seeds = list(range(42, 52))  # include baseline seed 42
rows, cols = 8, 5
nu_d, nu_n = [], []
identical = 0
qe_d, qe_n, te_d, te_n = [], [], [], []
for s in seeds:
    Wd, _ = som_lab.train_som(Xz, seed=s, init="data")
    Wn, _ = som_lab.train_som(Xz, seed=s, init="normal")
    same = np.array_equal(Wd, Wn)
    identical += same
    ed = som_lab.evaluate(Xz, Wd, y, rows, cols)
    en = som_lab.evaluate(Xz, Wn, y, rows, cols)
    nu_d.append(ed['nodes_used']); nu_n.append(en['nodes_used'])
    qe_d.append(ed['qe']); qe_n.append(en['qe']); te_d.append(ed['te']); te_n.append(en['te'])
    print(f"seed {s}: data nodes={ed['nodes_used']} normal nodes={en['nodes_used']} identical_weights={same}")
nu_d, nu_n = np.array(nu_d), np.array(nu_n)
print("identical weights per seed:", identical, "/", len(seeds))
print("nodes_used data:", nu_d, "mean", nu_d.mean())
print("nodes_used normal:", nu_n, "mean", nu_n.mean())
print("mean diff (normal - data):", (nu_n - nu_d).mean(), "max abs diff:", np.abs(nu_n-nu_d).max())
print("QE equal per seed:", np.allclose(qe_d, qe_n), "TE equal:", np.allclose(te_d, te_n))