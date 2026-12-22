import numpy as np, som_lab
X, Xz, y = som_lab.load_iris()

def run(seeds, alpha):
    res = []
    for s in seeds:
        W, info = som_lab.train_som(Xz, alpha=alpha, seed=s)
        ev = som_lab.evaluate(Xz, W, y, 8, 5)
        res.append(ev)
    return res

for name, seeds in [("seeds 40-45", list(range(40,46))), ("seeds 0-9", list(range(10)))]:
    base = run(seeds, (0.5, 0.01))
    hi   = run(seeds, (0.7, 0.01))
    tb = np.array([r["te"] for r in base]); th = np.array([r["te"] for r in hi])
    qb = np.array([r["qe"] for r in base]); qh = np.array([r["qe"] for r in hi])
    print(name)
    print("  base TE:", np.round(tb,4), "mean %.4f" % tb.mean())
    print("  hi   TE:", np.round(th,4), "mean %.4f" % th.mean())
    print("  diff(hi-base):", np.round(th-tb,4), "mean %.4f" % (th-tb).mean(),
          "hi>base in %d/%d seeds" % ((th>tb).sum(), len(seeds)))
    print("  base QE mean %.4f, hi QE mean %.4f" % (qb.mean(), qh.mean()))
    print("  purity base %.4f hi %.4f" % (np.mean([r["purity"] for r in base]), np.mean([r["purity"] for r in hi])))