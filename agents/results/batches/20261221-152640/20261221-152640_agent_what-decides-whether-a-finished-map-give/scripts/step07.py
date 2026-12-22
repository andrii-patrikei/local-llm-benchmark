import numpy as np
import som_lab
X, Xz, y = som_lab.load_iris()
is_set = np.array([s == "setosa" for s in y])
Xns = Xz[~is_set]
e = np.exp(-0.5)
alphaA, alphaB = 0.008/e, 0.004/e
acc = {"A": [], "B": [], "C": []}
for seed in range(100, 110):
    W, _ = som_lab.train_som(Xz, seed=seed)
    for name, steps, a in (("A",2000,alphaA),("B",4000,alphaB),("C",2000,alphaB)):
        Wc, _ = som_lab.train_som(Xns, steps=steps, alpha=(a,a), sigma=(1.0,1.0), seed=seed, init=W)
        acc[name].append(som_lab.evaluate(Xz, Wc, y, 8, 5))
for name in ("A","B","C"):
    qe = np.mean([m["qe"] for m in acc[name]])
    te = np.mean([m["te"] for m in acc[name]])
    nu = np.mean([m["nodes_used"] for m in acc[name]])
    pu = np.mean([m["purity"] for m in acc[name]])
    print("%s: mean QE=%.4f TE=%.4f nodes_used=%.1f purity=%.4f (10 seeds)" % (name, qe, te, nu, pu))