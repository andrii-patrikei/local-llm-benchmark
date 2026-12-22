import numpy as np, som_lab

X, Xz, y = som_lab.load_iris()

# baseline check seed 42
W, info = som_lab.train_som(Xz, seed=42)
ev = som_lab.evaluate(Xz, W, y, 8, 5)
print("seed42 baseline: QE=%.4f TE=%.4f purity=%.4f nodes=%d/%d" %
      (ev["qe"], ev["te"], ev["purity"], ev["nodes_used"], ev["nodes_total"]))

def run(alpha, seed):
    W, _ = som_lab.train_som(Xz, alpha=alpha, seed=seed)
    return som_lab.evaluate(Xz, W, y, 8, 5)

res = {}
for tag, alpha in [("a0.3", (0.3, 0.01)), ("a0.5", (0.5, 0.01))]:
    rows = []
    for s in range(10):
        ev = run(alpha, s)
        rows.append((ev["qe"], ev["te"], ev["purity"], ev["nodes_used"]))
    res[tag] = rows

for tag in res:
    arr = np.array(res[tag])
    print(tag, "QE per seed:", np.round(arr[:,0],4))
    print(tag, "TE per seed:", np.round(arr[:,1],4))
    print(tag, "purity:", np.round(arr[:,2],4), "nodes:", arr[:,3].astype(int))
    print(tag, "mean QE=%.4f sd=%.4f | mean TE=%.4f | mean purity=%.4f sd=%.4f" %
          (arr[:,0].mean(), arr[:,0].std(ddof=1), arr[:,1].mean(), arr[:,2].mean(), arr[:,2].std(ddof=1)))

d_qe = np.array(res["a0.3"])[:,0] - np.array(res["a0.5"])[:,0]
d_pu = np.array(res["a0.3"])[:,2] - np.array(res["a0.5"])[:,2]
d_te = np.array(res["a0.3"])[:,1] - np.array(res["a0.5"])[:,1]
print("paired diff (a0.3 - a0.5) QE:", np.round(d_qe,4), "mean %.4f sd %.4f" % (d_qe.mean(), d_qe.std(ddof=1)))
print("paired diff purity:", np.round(d_pu,4), "mean %.4f" % d_pu.mean())
print("paired diff TE:", np.round(d_te,4), "mean %.4f" % d_te.mean())
print("QE lower on", (d_qe<0).sum(), "/10 seeds; purity equal on", (d_pu==0).sum(), "; lower on", (d_pu<0).sum())
print("mean purity a0.3 >= 0.96?", np.array(res["a0.3"])[:,2].mean() >= 0.96)
print("mean QE a0.3 < 0.3706?", np.array(res["a0.3"])[:,0].mean() < 0.3706)
print("mean QE a0.5 (seeds 0-9) =", np.array(res["a0.5"])[:,0].mean())
