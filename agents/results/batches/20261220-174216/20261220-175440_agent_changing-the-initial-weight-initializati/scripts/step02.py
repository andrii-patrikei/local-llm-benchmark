import numpy as np
from som_lab import load_iris, train_som, evaluate

X, Xz, y = load_iris()

# 1) baseline reproduction
W, info = train_som(Xz, seed=42)
m = evaluate(Xz, W, y, 8, 5)
print("baseline seed42:", {k: (round(v,4) if isinstance(v,float) else v) for k,v in m.items()})

# 2) seeds 0-9, both inits, compare
rows = []
for seed in range(10):
    Wd, idd = train_som(Xz, seed=seed, init="data")
    Wn, inn = train_som(Xz, seed=seed, init="normal", init_scale=0.05)
    md = evaluate(Xz, Wd, y, 8, 5)
    mn = evaluate(Xz, Wn, y, 8, 5)
    same_W = np.array_equal(Wd, Wn)
    same_idx = np.array_equal(idd["sample_idx"], inn["sample_idx"])
    rows.append((seed, md["qe"], md["te"], mn["qe"], mn["te"], md["nodes_used"], mn["nodes_used"], md["purity"], mn["purity"], same_W, same_idx))
    print(f"seed {seed}: data QE={md['qe']:.4f} TE={md['te']:.4f} nu={md['nodes_used']} | normal QE={mn['qe']:.4f} TE={mn['te']:.4f} nu={mn['nodes_used']} | W identical={same_W} order identical={same_idx}")

te_d = np.array([r[2] for r in rows])
te_n = np.array([r[4] for r in rows])
qe_d = np.array([r[1] for r in rows])
qe_n = np.array([r[3] for r in rows])
print("\n--- summary over seeds 0-9 ---")
print("TE data: mean %.4f, std %.4f, min %.4f, max %.4f" % (te_d.mean(), te_d.std(), te_d.min(), te_d.max()))
print("TE normal: mean %.4f, std %.4f, min %.4f, max %.4f" % (te_n.mean(), te_n.std(), te_n.min(), te_n.max()))
print("QE data mean %.4f ; QE normal mean %.4f" % (qe_d.mean(), qe_n.mean()))
print("all W identical per seed:", all(r[9] for r in rows), "| all sample order identical:", all(r[10] for r in rows))
print("normal mean TE < 0.0267 ?", te_n.mean() < 0.0267, "| data mean TE < 0.0267 ?", te_d.mean() < 0.0267)
# seed 42 baseline TE for reference
print("baseline seed42 TE (from run above):", round(m['te'],4))