import som_lab, numpy as np
X, Xz, y = som_lab.load_iris()
seeds = list(range(1, 11))
res = {}
for init in ("data", "normal"):
    rows = []
    for s in seeds:
        W, _ = som_lab.train_som(Xz, seed=s, init=init)
        ev = som_lab.evaluate(Xz, W, y, 8, 5)
        rows.append((ev['nodes_used'], ev['qe'], ev['te'], ev['purity']))
    res[init] = rows
    nu = np.array([r[0] for r in rows])
    print(init, "nodes_used per seed:", nu.tolist(),
          "| mean %.2f  std %.2f" % (nu.mean(), nu.std(ddof=1)))
    print("   QE mean %.4f  TE mean %.4f  purity mean %.4f" %
          (np.mean([r[1] for r in rows]), np.mean([r[2] for r in rows]), np.mean([r[3] for r in rows])))
d = np.array([res['normal'][i][0] - res['data'][i][0] for i in range(10)])
print("paired diff (normal-data) per seed:", d.tolist(), "mean %.2f" % d.mean())
print("seeds where normal > data:", int((d > 0).sum()), " equal:", int((d == 0).sum()), " less:", int((d < 0).sum()))