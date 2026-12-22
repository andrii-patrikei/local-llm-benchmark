from som_lab import load_iris, train_som, evaluate
import numpy as np

X, Xz, y = load_iris()
seeds = list(range(10))
rows_d, rows_n = [], []
identical = 0
for sd in seeds:
    Wd, id_ = train_som(Xz, seed=sd, init="data")
    Wn, _ = train_som(Xz, seed=sd, init="normal")
    if np.array_equal(Wd, Wn):
        identical += 1
    md = evaluate(Xz, Wd, y, 8, 5)
    mn = evaluate(Xz, Wn, y, 8, 5)
    rows_d.append(md); rows_n.append(mn)
    print(f"seed {sd}: data nu={md['nodes_used']} qe={md['qe']:.4f} te={md['te']:.4f} | normal nu={mn['nodes_used']} qe={mn['qe']:.4f} te={mn['te']:.4f}")

nu_d = np.array([r['nodes_used'] for r in rows_d])
nu_n = np.array([r['nodes_used'] for r in rows_n])
qe_d = np.array([r['qe'] for r in rows_d]); qe_n = np.array([r['qe'] for r in rows_n])
print("bit-identical W per seed:", identical, "/10")
print("mean nodes_used data:", nu_d.mean(), "normal:", nu_n.mean())
print("paired diff (normal-data):", (nu_n-nu_d), "mean:", (nu_n-nu_d).mean())
print("max |QE diff|:", np.abs(qe_n-qe_d).max())