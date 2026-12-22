import numpy as np
from som_lab import load_iris, train_som, evaluate, distances, topographic_error

X, Xz, y = load_iris()

# baseline check
W, _ = train_som(Xz, seed=42)
m = evaluate(Xz, W, y, 8, 5)
print("baseline seed42:", {k: (round(v,4) if isinstance(v,float) else v) for k,v in m.items()})

seeds = list(range(10))
res = {}
for rows, cols in [(8,5),(10,5)]:
    for sd in seeds:
        W, _ = train_som(Xz, rows=rows, cols=cols, seed=sd)
        mm = evaluate(Xz, W, y, rows, cols)
        d2 = distances(Xz, W)
        # TE restricted to versicolor/virginica samples
        mask = (y=="versicolor")|(y=="virginica")
        te_vv = topographic_error(d2[mask], cols)
        res[(rows,cols,sd)] = dict(mm, te_vv=te_vv)

for key in [(8,5),(10,5)]:
    te = np.array([res[(key[0],key[1],s)]["te"] for s in seeds])
    qe = np.array([res[(key[0],key[1],s)]["qe"] for s in seeds])
    vv = np.array([res[(key[0],key[1],s)]["te_vv"] for s in seeds])
    pu = np.array([res[(key[0],key[1],s)]["purity"] for s in seeds])
    nu = np.array([res[(key[0],key[1],s)]["nodes_used"] for s in seeds])
    print(f"{key[0]}x{key[1]}: TE mean {te.mean():.4f} std {te.std(ddof=1):.4f} per-seed {np.round(te,4)}")
    print(f"      QE mean {qe.mean():.4f} std {qe.std(ddof=1):.4f}")
    print(f"      TE(v&v) mean {vv.mean():.4f} per-seed {np.round(vv,4)}")
    print(f"      purity mean {pu.mean():.4f}; nodes_used mean {nu.mean():.1f}")

# paired comparison
te8 = np.array([res[(8,5,s)]["te"] for s in seeds])
te10 = np.array([res[(10,5,s)]["te"] for s in seeds])
diff = te10 - te8
print("paired TE diff (10x5 - 8x5): per-seed", np.round(diff,4))
print("mean diff %.4f, std %.4f; wins(10x5 lower): %d/10, ties %d" % (diff.mean(), diff.std(ddof=1), (diff<0).sum(), (diff==0).sum()))
vv8 = np.array([res[(8,5,s)]["te_vv"] for s in seeds])
vv10 = np.array([res[(10,5,s)]["te_vv"] for s in seeds])
dv = vv10-vv8
print("paired TE(v&v) diff: mean %.4f; 10x5 lower in %d/10" % (dv.mean(), (dv<0).sum()))
print("mean TE 10x5 vs seed42 baseline 0.0267:", te10.mean(), te10.mean() < 0.0267)
