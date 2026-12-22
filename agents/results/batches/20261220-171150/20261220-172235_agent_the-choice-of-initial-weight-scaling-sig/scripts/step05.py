import som_lab, numpy as np
X, Xz, y = som_lab.load_iris()
for seedset in [list(range(1, 21)), list(range(100, 110))]:
    res = {}
    for init in ("data", "normal"):
        rows = []
        for s in seedset:
            W, _ = som_lab.train_som(Xz, seed=s, init=init)
            ev = som_lab.evaluate(Xz, W, y, 8, 5)
            rows.append((ev['nodes_used'], ev['qe'], ev['te']))
        res[init] = rows
        nu = np.array([r[0] for r in rows])
        print("seeds %d-%d  %s: nodes_used %s mean %.2f | QE mean %.4f | TE mean %.4f" %
              (seedset[0], seedset[-1], init, nu.tolist(), nu.mean(),
               np.mean([r[1] for r in rows]), np.mean([r[2] for r in rows])))
    d = np.array([res['normal'][i][0] - res['data'][i][0] for i in range(len(seedset))])
    print("   paired diff mean %.2f, nonzero diffs: %s" % (d.mean(), d.tolist()))