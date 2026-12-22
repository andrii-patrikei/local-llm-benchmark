import numpy as np, som_lab

X, Xz, y = som_lab.load_iris()

# Baseline check, seed 42 defaults
W, info = som_lab.train_som(Xz, seed=42)
ev = som_lab.evaluate(Xz, W, y, 8, 5)
print("baseline seed42:", {k: round(v, 4) for k, v in ev.items()})

def run(rows, cols, seed):
    W, _ = som_lab.train_som(Xz, rows=rows, cols=cols, seed=seed)
    return som_lab.evaluate(Xz, W, y, rows, cols)

# 7x3 grid, seeds 0-9
res73 = [run(7, 3, s) for s in range(10)]
nu73 = np.array([r["nodes_used"] for r in res73])
frac73 = nu73 / 21.0
print("7x3 nodes_used:", nu73.tolist())
print("7x3 frac:", np.round(frac73, 4).tolist())
print("7x3 mean used:", nu73.mean(), " threshold 0.70*21 =", 0.70*21)
print("7x3 mean frac:", frac73.mean(), " seeds with frac>0.70:", int((frac73>0.70).sum()),
      " seeds with frac>0.875:", int((frac73>0.875).sum()))
qe = np.array([r["qe"] for r in res73]); te = np.array([r["te"] for r in res73])
pu = np.array([r["purity"] for r in res73])
print("7x3 QE mean/min/max:", qe.mean(), qe.min(), qe.max())
print("7x3 TE mean:", te.mean(), " purity mean:", pu.mean())

# Baseline 8x5, seeds 0-9 for same-seed utilization comparison
res85 = [run(8, 5, s) for s in range(10)]
nu85 = np.array([r["nodes_used"] for r in res85])
frac85 = nu85 / 40.0
print("8x5 nodes_used:", nu85.tolist())
print("8x5 frac:", np.round(frac85, 4).tolist())
print("8x5 mean used:", nu85.mean(), " mean frac:", frac85.mean())
print("8x5 seeds frac>0.70:", int((frac85>0.70).sum()), " seeds frac>0.875:", int((frac85>0.875).sum()))
qe85 = np.array([r["qe"] for r in res85]); te85 = np.array([r["te"] for r in res85])
print("8x5 QE mean:", qe85.mean(), " TE mean:", te85.mean())

# paired per-seed comparison of fractions
d = frac73 - frac85
print("paired frac diff (7x3 - 8x5): mean", d.mean(), "min", d.min(), "max", d.max(),
      " positive seeds:", int((d>0).sum()))