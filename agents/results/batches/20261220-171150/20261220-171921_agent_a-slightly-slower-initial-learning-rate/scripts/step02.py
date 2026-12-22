import som_lab, numpy as np
X, Xz, y = som_lab.load_iris()
res = {}
for label, alpha in [("a0.5", (0.5,0.01)), ("a0.3", (0.3,0.01))]:
    for seed in range(10):
        W, info = som_lab.train_som(Xz, alpha=alpha, seed=seed)
        ev = som_lab.evaluate(Xz, W, y, 8, 5)
        res[(label, seed)] = ev
    print(label, "done")

for label in ["a0.5", "a0.3"]:
    qe = [res[(label,s)]["qe"] for s in range(10)]
    te = [res[(label,s)]["te"] for s in range(10)]
    pu = [res[(label,s)]["purity"] for s in range(10)]
    nu = [res[(label,s)]["nodes_used"] for s in range(10)]
    print(label)
    print("  QE mean %.4f sd %.4f min %.4f max %.4f" % (np.mean(qe), np.std(qe), min(qe), max(qe)))
    print("  TE mean %.4f  purity mean %.4f sd %.4f" % (np.mean(te), np.mean(pu), np.std(pu)))
    print("  purity per seed:", [round(p,4) for p in pu])
    print("  QE per seed:", [round(q,4) for q in qe])
    print("  nodes used:", nu)

qe03 = [res[("a0.3",s)]["qe"] for s in range(10)]
pu03 = [res[("a0.3",s)]["purity"] for s in range(10)]
print("seeds a0.3 with QE < 0.3706:", sum(1 for q in qe03 if q < 0.3706))
print("seeds a0.3 with purity >= 0.96:", sum(1 for p in pu03 if p >= 0.96))
qe05 = [res[("a0.5",s)]["qe"] for s in range(10)]
print("mean QE a0.5 seeds0-9 %.4f, a0.3 %.4f, diff %.4f" % (np.mean(qe05), np.mean(qe03), np.mean(qe05)-np.mean(qe03)))
print("per-seed QE diff (a0.3 - a0.5):", [round(res[("a0.3",s)]["qe"]-res[("a0.5",s)]["qe"],4) for s in range(10)])
