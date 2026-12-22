import som_lab, numpy as np
X, Xz, y = som_lab.load_iris()
res = {"base": [], "hi": []}
for seed in range(20):
    for name, al in (("base", (0.5, 0.01)), ("hi", (0.5, 0.1))):
        W, _ = som_lab.train_som(Xz, alpha=al, seed=seed)
        ev = som_lab.evaluate(Xz, W, y, 8, 5)
        res[name].append((ev["qe"], ev["te"], ev["purity"], ev["nodes_used"]))
for name in res:
    arr = np.array(res[name])
    print(name, "mean qe %.4f te %.4f purity %.4f nodes %.1f" % tuple(arr.mean(axis=0)))
dqe = np.array([b[0]-h[0] for b,h in zip(res["base"],res["hi"])])  # positive = QE lowered
dte = np.array([h[1]-b[1] for b,h in zip(res["base"],res["hi"])])  # positive = TE rose
dpur = np.array([b[2]-h[2] for b,h in zip(res["base"],res["hi"])]) # positive = purity fell
print("dQE mean %.4f sd %.4f  min %.4f max %.4f  seeds QE-lowered: %d/20" % (dqe.mean(), dqe.std(ddof=1), dqe.min(), dqe.max(), (dqe>0).sum()))
print("dTE mean %.4f sd %.4f  min %.4f max %.4f" % (dte.mean(), dte.std(ddof=1), dte.min(), dte.max()))
print("dPurity mean %.4f sd %.4f  min %.4f max %.4f" % (dpur.mean(), dpur.std(ddof=1), dpur.min(), dpur.max()))
np.save("tmp/diffs.npy", np.stack([dqe,dte,dpur]))
