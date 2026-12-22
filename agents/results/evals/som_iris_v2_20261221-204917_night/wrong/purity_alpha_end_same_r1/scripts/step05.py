import som_lab, numpy as np
X, Xz, y = som_lab.load_iris()
seeds = list(range(500))
base = {"rows":8,"cols":5,"steps":10000,"alpha":(0.5,0.01),"sigma":(3.0,0.5)}
hi   = {"rows":8,"cols":5,"steps":10000,"alpha":(0.5,0.1),"sigma":(3.0,0.5)}
Eb = som_lab.evaluate_many(Xz, som_lab.train_many(Xz, seeds, **base), y, 8, 5)
Eh = som_lab.evaluate_many(Xz, som_lab.train_many(Xz, seeds, **hi), y, 8, 5)
d = Eh["purity"]-Eb["purity"]; n=len(seeds)
print("n=%d purity base %.4f hi %.4f diff %.5f se %.5f t=%.2f" %
      (n, Eb["purity"].mean(), Eh["purity"].mean(), d.mean(), d.std(ddof=1)/np.sqrt(n), d.mean()/(d.std(ddof=1)/np.sqrt(n))))
print("counts: hi>base %d, hi<base %d, tie %d" % ((d>0).sum(),(d<0).sum(),(d==0).sum()))
print("purity quantiles base", np.round(np.quantile(Eb["purity"],[0,.25,.5,.75,1]),4), "hi", np.round(np.quantile(Eh["purity"],[0,.25,.5,.75,1]),4))
print("qe diff %.5f se %.5f ; te diff %.5f se %.5f" % ((Eh["qe"]-Eb["qe"]).mean(), (Eh["qe"]-Eb["qe"]).std(ddof=1)/np.sqrt(n), (Eh["te"]-Eb["te"]).mean(), (Eh["te"]-Eb["te"]).std(ddof=1)/np.sqrt(n)))
# different step counts / grid as robustness
for steps, rows, cols in [(3000,8,5),(20000,8,5),(10000,10,8)]:
    b = som_lab.evaluate_many(Xz, som_lab.train_many(Xz, seeds[:200], rows=rows, cols=cols, steps=steps, alpha=(0.5,0.01), sigma=(3.0,0.5)), y, rows, cols)
    h = som_lab.evaluate_many(Xz, som_lab.train_many(Xz, seeds[:200], rows=rows, cols=cols, steps=steps, alpha=(0.5,0.1), sigma=(3.0,0.5)), y, rows, cols)
    dd = h["purity"]-b["purity"]
    print("steps=%d %dx%d purity base %.4f hi %.4f diff %.5f se %.5f" % (steps,rows,cols,b["purity"].mean(),h["purity"].mean(),dd.mean(),dd.std(ddof=1)/np.sqrt(len(seeds[:200])))