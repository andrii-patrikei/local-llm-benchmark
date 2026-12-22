import som_lab, numpy as np
X, Xz, y = som_lab.load_iris()
seeds = range(10)
res = {"8x5": [], "10x5": []}
for setting, (rows, cols) in [("8x5", (8,5)), ("10x5", (10,5))]:
    for s in seeds:
        W, info = som_lab.train_som(Xz, rows=rows, cols=cols, seed=s)
        d2 = som_lab.distances(Xz, W)
        r = som_lab.evaluate(Xz, W, y, rows, cols)
        # extra: TE restricted to versicolor/virginica, purity per species
        order = np.argsort(d2, axis=1)
        b1, b2 = order[:,0], order[:,1]
        r1, c1 = np.divmod(b1, cols); r2, c2 = np.divmod(b2, cols)
        adj = (np.abs(r1-r2) <= 1) & (np.abs(c1-c2) <= 1)
        vv = (y == "versicolor") | (y == "virginica")
        te_vv = float((~adj[vv]).mean())
        pur = {}
        for sp in ["setosa","versicolor","virginica"]:
            m = y == sp
            pur[sp] = float(np.mean(som_lab.node_species(Xz, W, y)[m] == None)) if False else 0.0
        # purity per species: majority species of assigned node
        ns = som_lab.node_species(Xz, W, y)
        for sp in ["setosa","versicolor","virginica"]:
            m = y == sp
            maj = np.array([y[ns[ns==k]].mode[0] if hasattr(np, 'mode') else None for k in ns[m]])
        # simpler: node majority via counting
        maj_node = np.empty(len(ns), dtype=object)
        for k in np.unique(ns):
            idx = ns == k
            vals, cnts = np.unique(y[idx], return_counts=True)
            maj_node[k] = vals[cnts.argmax()]
        for sp in ["setosa","versicolor","virginica"]:
            m = y == sp
            pur[sp] = float(np.mean(maj_node[ns[m]] == sp))
        res[setting].append(dict(seed=s, te=r["te"], qe=r["qe"], purity=r["purity"],
                                 nu=r["nodes_used"], te_vv=te_vv, **{f"pur_{k}":v for k,v in pur.items()}))
for setting in res:
    arr = res[setting]
    print(setting)
    for a in arr:
        print(f"  seed {a['seed']}: TE={a['te']:.4f} QE={a['qe']:.4f} pur={a['purity']:.4f} nodes={a['nu']} TE_vv={a['te_vv']:.4f} pur_vv={a['pur_versicolor']:.3f}/{a['pur_virginica']:.3f} pur_set={a['pur_setosa']:.3f}")
    for key in ["te","qe","purity","te_vv"]:
        vals = np.array([a[key] for a in arr])
        print(f"  mean {key}: {vals.mean():.4f}  min {vals.min():.4f}  max {vals.max():.4f}")
d_te = np.array([a["te"] for a in res["10x5"]]) - np.array([a["te"] for a in res["8x5"]])
print("per-seed TE diff (10x5 - 8x5):", np.round(d_te,4), "mean:", round(d_te.mean(),4), "wins 10x5:", int((d_te<0).sum()), "ties:", int((d_te==0).sum()))
print("10x5 mean TE vs 0.0267:", np.array([a["te"] for a in res["10x5"]]).mean())