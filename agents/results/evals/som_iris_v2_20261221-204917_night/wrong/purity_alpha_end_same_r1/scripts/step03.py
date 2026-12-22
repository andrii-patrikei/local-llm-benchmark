import som_lab, numpy as np
X, Xz, y = som_lab.load_iris()
seeds = list(range(200))
base = {"rows":8,"cols":5,"steps":10000,"alpha":(0.5,0.01),"sigma":(3.0,0.5)}
hi   = {"rows":8,"cols":5,"steps":10000,"alpha":(0.5,0.1),"sigma":(3.0,0.5)}
Wb = som_lab.train_many(Xz, seeds, **base)
Wh = som_lab.train_many(Xz, seeds, **hi)
Eb = som_lab.evaluate_many(Xz, Wb, y, 8, 5)
Eh = som_lab.evaluate_many(Xz, Wh, y, 8, 5)
d = Eh["purity"] - Eb["purity"]
print("purity mean base %.4f  hi %.4f  mean diff %.5f  se %.5f" %
      (Eb["purity"].mean(), Eh["purity"].mean(), d.mean(), d.std(ddof=1)/np.sqrt(len(seeds))))
print("purity spread base sd %.4f hi sd %.4f ; hi<base %d, hi>base %d, equal %d" %
      (Eb["purity"].std(ddof=1), Eh["purity"].std(ddof=1), (d<0).sum(), (d>0).sum(), (d==0).sum()))
for k in ("qe","te","nodes_used"):
    dd = Eh[k]-Eb[k]
    print("%s mean base %.4f hi %.4f diff %.5f se %.5f" % (k, Eb[k].mean(), Eh[k].mean(), dd.mean(), dd.std(ddof=1)/np.sqrt(len(seeds))))