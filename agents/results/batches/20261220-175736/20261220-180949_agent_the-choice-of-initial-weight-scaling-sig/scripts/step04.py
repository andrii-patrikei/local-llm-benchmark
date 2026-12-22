import som_lab, numpy as np
X, Xz, y = som_lab.load_iris()
def run(seeds, **kw):
    out=[]
    for s in seeds:
        W,_ = som_lab.train_som(Xz, seed=s, **kw)
        r = som_lab.evaluate(Xz, W, y, kw.get("rows",8), kw.get("cols",5))
        out.append((s, r["nodes_used"], r["qe"], r["te"], r["purity"]))
    return out
seeds20 = list(range(20))
a = run(seeds20, init="data"); b = run(seeds20, init="normal")
na=np.array([x[1] for x in a]); nb=np.array([x[1] for x in b])
print("20 seeds nodes_used: data mean %.3f  normal mean %.3f  equal per seed %d/20  diffs %s" % (na.mean(), nb.mean(), (na==nb).sum(), (nb-na)))
print("QE mean data %.6f normal %.6f; TE mean data %.4f normal %.4f" % (np.mean([x[2] for x in a]), np.mean([x[2] for x in b]), np.mean([x[3] for x in a]), np.mean([x[3] for x in b])))
print("data nodes distribution:", np.bincount(na)[30:40])
# different init_scale for "normal"
c = run(seeds20, init="normal", init_scale=0.5); d = run(seeds20, init="normal", init_scale=2.0)
print("init_scale 0.05/0.5/2.0 mean nodes:", na.mean(), np.mean([x[1] for x in c]), np.mean([x[1] for x in d]),
      "| equal to data per seed:", (np.array([x[1] for x in c])==na).sum(), (np.array([x[1] for x in d])==na).sum())
# short training where init should matter
for steps in (100, 300, 1000):
    e = run(seeds20, steps=steps, init="data"); f = run(seeds20, steps=steps, init="normal")
    ne=np.array([x[1] for x in e]); nf=np.array([x[1] for x in f])
    print("steps=%d mean nodes data %.2f normal %.2f equal %d/20  meanQE %.4f/%.4f" % (steps, ne.mean(), nf.mean(), (ne==nf).sum(), np.mean([x[2] for x in e]), np.mean([x[2] for x in f])))