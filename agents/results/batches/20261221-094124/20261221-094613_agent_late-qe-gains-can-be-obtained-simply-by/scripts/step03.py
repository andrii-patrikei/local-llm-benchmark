import som_lab, numpy as np
d = np.load("tmp/diffs.npy")
dqe, dte, dpur = d
print("seeds with TE rise > 0.005:", (dte > 0.005).sum(), "/20; values:", np.round(dte,4))
print("seeds with purity fall > 0.02:", (dpur > 0.02).sum(), "/20")
print("seeds with QE drop >= 0.01:", (dqe >= 0.01).sum(), "/20")
# second seed range as independent check
X, Xz, y = som_lab.load_iris()
r = {n: [] for n in ("base","hi")}
for seed in range(20, 40):
    for n, al in (("base",(0.5,0.01)), ("hi",(0.5,0.1))):
        W,_ = som_lab.train_som(Xz, alpha=al, seed=seed)
        r[n].append(som_lab.evaluate(Xz, W, y, 8, 5))
for n in r:
    print(n, "mean qe %.4f te %.4f purity %.4f" % (np.mean([e["qe"] for e in r[n]]), np.mean([e["te"] for e in r[n]]), np.mean([e["purity"] for e in r[n]])))
q = np.mean([b["qe"]-h["qe"] for b,h in zip(r["base"],r["hi"])])
t = np.mean([h["te"]-b["te"] for b,h in zip(r["base"],r["hi"])])
p = np.mean([b["purity"]-h["purity"] for b,h in zip(r["base"],r["hi"])])
print("seeds 20-39: dQE %.4f dTE %.4f dPurity %.4f" % (q,t,p))
