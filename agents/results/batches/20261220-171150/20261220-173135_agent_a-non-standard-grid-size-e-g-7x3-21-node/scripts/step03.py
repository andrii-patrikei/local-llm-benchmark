import numpy as np
from som_lab import load_iris, train_som, evaluate
X, Xz, y = load_iris()

def run(rows, cols, seeds):
    res = []
    for s in seeds:
        W, info = train_som(Xz, rows=rows, cols=cols, seed=s)
        ev = evaluate(Xz, W, y, rows=rows, cols=cols)
        res.append((s, ev['qe'], ev['te'], ev['nodes_used'], ev['purity']))
    return res

seeds = list(range(10))
r73 = run(7, 3, seeds)
r85 = run(8, 5, seeds)

for name, res, total in [("7x3", r73, 21), ("8x5", r85, 40)]:
    nu = np.array([r[3] for r in res])
    print(name, "nodes_used per seed:", list(nu), f"mean={nu.mean():.2f} frac={nu.mean()/total:.4f}")
    print("  unused per seed:", list(total - nu), f"mean unused={(total-nu).mean():.2f}")
    print("  QE:", [round(r[1],4) for r in res], f"mean={np.mean([r[1] for r in res]):.4f}")
    print("  TE:", [round(r[2],4) for r in res], f"mean={np.mean([r[2] for r in res]):.4f}")
    print("  purity mean:", round(np.mean([r[4] for r in res]),4))

print("threshold 0.70*21 =", 0.70*21)
print("baseline frac 35/40 =", 35/40)
print("7x3 seeds with frac>0.875:", sum(1 for r in r73 if r[3]/21 > 35/40))
print("7x3 seeds with frac>0.70:", sum(1 for r in r73 if r[3]/21 > 0.70))
print("8x5 seeds with frac>0.875:", sum(1 for r in r85 if r[3]/40 > 35/40))