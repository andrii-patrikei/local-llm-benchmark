import numpy as np, som_lab
from som_lab import load_iris, train_som, evaluate
X, Xz, y = load_iris()

rows_results = {}
for init in ("data", "normal"):
    tes, qes = [], []
    for s in range(10):
        W, _ = train_som(Xz, seed=s, init=init)
        r = evaluate(Xz, W, y, rows=8, cols=5)
        tes.append(r["te"]); qes.append(r["qe"])
    rows_results[init] = (tes, qes)
    print(init, "TE :", [round(t,4) for t in tes])
    print(init, "QE :", [round(q,4) for q in qes])

td = np.array(rows_results["data"][0]); tn = np.array(rows_results["normal"][0])
qd = np.array(rows_results["data"][1]); qn = np.array(rows_results["normal"][1])
print("mean TE data %.4f normal %.4f | sd data %.4f normal %.4f" % (td.mean(), tn.mean(), td.std(ddof=1), tn.std(ddof=1)))
print("mean QE data %.4f normal %.4f" % (qd.mean(), qn.mean()))
print("paired TE diff mean %.4f sd %.4f" % ((tn-td).mean(), (tn-td).std(ddof=1)))