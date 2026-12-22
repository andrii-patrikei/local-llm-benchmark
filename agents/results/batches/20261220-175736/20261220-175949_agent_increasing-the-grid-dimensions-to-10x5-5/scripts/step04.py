import som_lab, numpy as np
X, Xz, y = som_lab.load_iris()

def species_purity(Xz, W, y, cols):
    ns = som_lab.node_species(Xz, W, y)
    maj = {}
    for k in np.unique(ns):
        vals, cnts = np.unique(y[ns == k], return_counts=True)
        maj[k] = vals[cnts.argmax()]
    out = {}
    for sp in ["setosa", "versicolor", "virginica"]:
        m = y == sp
        out[sp] = float(np.mean(np.array([maj[ns[i]] == sp for i in range(len(ns))])[m]))
    return out

pur8, pur10 = [], []
qe8, qe10 = [], []
for s in range(20):
    W8, _ = som_lab.train_som(Xz, rows=8, cols=5, seed=s)
    W10, _ = som_lab.train_som(Xz, rows=10, cols=5, seed=s)
    r8 = som_lab.evaluate(Xz, W8, y, 8, 5)
    r10 = som_lab.evaluate(Xz, W10, y, 10, 5)
    qe8.append(r8["qe"]); qe10.append(r10["qe"])
    if s < 10:
        pur8.append(species_purity(Xz, W8, y, 5))
        pur10.append(species_purity(Xz, W10, y, 5))

for name, ps in [("8x5", pur8), ("10x5", pur10)]:
    for sp in ["setosa", "versicolor", "virginica"]:
        v = np.array([p[sp] for p in ps])
        print(f"{name} {sp}: min {v.min():.3f} max {v.max():.3f} mean {v.mean():.3f} (seeds 0-9)")

qe8 = np.array(qe8); qe10 = np.array(qe10)
print(f"QE mean seeds 0-19: 8x5 {qe8.mean():.4f}  10x5 {qe10.mean():.4f}")
print(f"QE mean seeds 10-19: 8x5 {qe8[10:].mean():.4f}  10x5 {qe10[10:].mean():.4f}")
print("per-seed QE (10-19) 8x5:", np.round(qe8[10:],4))
print("per-seed QE (10-19) 10x5:", np.round(qe10[10:],4))