import numpy as np, som_lab
X, Xz, y = som_lab.load_iris()

seeds = list(range(10))
rows_rows = {}
for s in seeds:
    W, info = som_lab.train_som(Xz, steps=20000, seed=s, record_every=100)
    tr = dict(info["qe_trace"])
    qe = {k: tr[k] for k in (100,500,1000,2000,4000,10000,20000) if k in tr}
    rows_rows[s] = qe
    m = som_lab.evaluate(Xz, W, y, 8, 5)
    qe[20000] = m["qe"]   # final weights (same as trace at 20000, check)
    print(s, {k: round(v,4) for k,v in sorted(qe.items())}, "TE", round(m["te"],4))

import json
np.save("tmp_trace.npy", np.array([[rows_rows[s][k] for k in sorted(rows_rows[s])] for s in seeds]))
print("keys", sorted(rows_rows[0].keys()))

fracs = []
for s in seeds:
    q = rows_rows[s]
    R = q[500] - q[20000]; C = q[500] - q[2000]
    fracs.append(C/R)
    print("seed", s, "R=%.4f C=%.4f frac=%.4f" % (R, C, C/R), ">=0.80:", C/R >= 0.80)
print("mean frac", round(float(np.mean(fracs)),4), "min", round(float(np.min(fracs)),4), "count>=0.8", sum(f>=0.8 for f in fracs))
print("mean QE 2000", round(float(np.mean([rows_rows[s][2000] for s in seeds])),4),
      "mean QE 20000", round(float(np.mean([rows_rows[s][20000] for s in seeds])),4))