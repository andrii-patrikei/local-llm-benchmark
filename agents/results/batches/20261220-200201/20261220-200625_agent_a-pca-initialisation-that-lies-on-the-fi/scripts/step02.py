import som_lab, numpy as np
X, Xz, y = som_lab.load_iris()
seeds = list(range(20))
res = {}
for init in ("data", "pca"):
    te, qe, pu = [], [], []
    for s in seeds:
        W, info = som_lab.train_som(Xz, seed=s, init=init)
        ev = som_lab.evaluate(Xz, W, y, 8, 5)
        te.append(ev["te"]); qe.append(ev["qe"]); pu.append(ev["purity"])
    res[init] = (np.array(te), np.array(qe), np.array(pu))

for init in ("data", "pca"):
    te, qe, pu = res[init]
    print(f"init={init:5s} TE mean={te.mean():.4f} std={te.std(ddof=1):.4f} min={te.min():.4f} max={te.max():.4f} "
          f"| QE mean={qe.mean():.4f} std={qe.std(ddof=1):.4f} | purity mean={pu.mean():.4f}")

t_d, t_p = res["data"][0], res["pca"][0]
ratio = t_p.std(ddof=1) / t_d.std(ddof=1)
print(f"std ratio pca/data = {ratio:.3f}  (prediction needs >= 1.30)")
print("per-seed TE (data):", np.round(t_d, 4))
print("per-seed TE (pca) :", np.round(t_p, 4))
# also compare means and paired differences
d = t_p - t_d
print(f"paired diff mean={d.mean():.4f} std={d.std(ddof=1):.4f} wins(pca worse)={np.sum(d>0)} ties={np.sum(d==0)}")
print(f"QE diff mean={(res['pca'][1]-res['data'][1]).mean():.4f}")
print(f"purity diff mean={(res['pca'][2]-res['data'][2]).mean():.4f}")