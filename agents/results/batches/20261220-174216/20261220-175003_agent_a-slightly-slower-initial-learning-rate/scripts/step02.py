import som_lab, numpy as np
X, Xz, y = som_lab.load_iris()

def run(al, seed):
    W, _ = som_lab.train_som(Xz, alpha=al, seed=seed)
    return som_lab.evaluate(Xz, W, y, 8, 5)

seeds = list(range(10))
res = {}
for al, name in [((0.5,0.01),"base0.5"), ((0.3,0.01),"slow0.3")]:
    rows = [run(al, s) for s in seeds]
    res[name] = rows
    qe = np.array([r["qe"] for r in rows]); pu = np.array([r["purity"] for r in rows]); te = np.array([r["te"] for r in rows])
    print(name, "QE mean %.4f"%qe.mean(), "min %.4f max %.4f"%(qe.min(),qe.max()),
          "| purity mean %.4f min %.4f"%(pu.mean(),pu.min()),
          "| TE mean %.4f"%te.mean())

qe_b = np.array([r["qe"] for r in res["base0.5"]]); qe_s = np.array([r["qe"] for r in res["slow0.3"]])
pu_b = np.array([r["purity"] for r in res["base0.5"]]); pu_s = np.array([r["purity"] for r in res["slow0.3"]])
d = qe_s - qe_b
print("per-seed QE base:", np.round(qe_b,4))
print("per-seed QE slow:", np.round(qe_s,4))
print("diff slow-base: mean %.4f, negative on %d/10 seeds, spread %.4f"%(d.mean(), (d<0).sum(), d.std()))
print("per-seed purity base:", np.round(pu_b,4))
print("per-seed purity slow:", np.round(pu_s,4))
print("seeds with slow purity < 0.96:", [s for s in seeds if pu_s[s]<0.96])
print("seeds with slow QE < 0.3706:", [s for s in seeds if qe_s[s]<0.3706])