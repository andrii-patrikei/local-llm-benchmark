import som_lab, numpy as np
X, Xz, y = som_lab.load_iris()
seeds = list(range(10)) + list(range(100,110))
rows={}
for init in ["data","normal"]:
    for s in seeds:
        W, info = som_lab.train_som(Xz, seed=s, init=init)
        r = som_lab.evaluate(Xz, W, y, 8, 5)
        rows.setdefault(s,{})[init]=r
        rows[s][init+"_W"]=W
for s in seeds:
    d,n = rows[s]["data"], rows[s]["normal"]
    ident = np.array_equal(rows[s]["data_W"], rows[s]["normal_W"])
    print(f"seed {s:3d} data nu={d['nodes_used']} te={d['te']:.4f} qe={d['qe']:.4f} pur={d['purity']:.4f} | "
          f"normal nu={n['nodes_used']} te={n['te']:.4f} qe={n['qe']:.4f} pur={n['purity']:.4f} identical_W={ident}")
for k in ["nodes_used","qe","te","purity"]:
    a=np.array([rows[s]["data"][k] for s in seeds], float)
    b=np.array([rows[s]["normal"][k] for s in seeds], float)
    print(k, "data mean", a.mean(), "normal mean", b.mean(), "diff", (b-a).mean(), "equal per seed:", bool(np.all(a==b)))
nident = sum(np.array_equal(rows[s]["data_W"], rows[s]["normal_W"]) for s in seeds)
print("identical weights seeds:", nident, "/", len(seeds))