import som_lab, numpy as np

X, Xz, y = som_lab.load_iris()
W, info = som_lab.train_som(Xz, seed=42)
ev = som_lab.evaluate(Xz, W, y, 8, 5)
print("baseline seed42:", {k: (round(v,4) if isinstance(v,float) else v) for k,v in ev.items()})

# seeds 0-9 both inits
res = {}
for init in ["data", "normal"]:
    rows = []
    for seed in range(10):
        Ws, _ = som_lab.train_som(Xz, seed=seed, init=init)
        evs = som_lab.evaluate(Xz, Ws, y, 8, 5)
        rows.append((seed, evs["qe"], evs["te"], evs["nodes_used"], evs["purity"]))
    res[init] = rows

import numpy as np
te_d = np.array([r[2] for r in res["data"]])
te_n = np.array([r[2] for r in res["normal"]])
qe_d = np.array([r[1] for r in res["data"]])
qe_n = np.array([r[1] for r in res["normal"]])
print("per-seed TE data  :", np.round(te_d,4).tolist())
print("per-seed TE normal:", np.round(te_n,4).tolist())
print("mean TE data : %.4f  mean TE normal: %.4f" % (te_d.mean(), te_n.mean()))
print("mean QE data : %.4f  mean QE normal: %.4f" % (qe_d.mean(), qe_n.mean()))
print("TE identical per seed:", np.array_equal(te_d, te_n))
print("QE identical per seed:", np.array_equal(qe_d, qe_n))
print("max |TE diff|:", np.abs(te_d-te_n).max())