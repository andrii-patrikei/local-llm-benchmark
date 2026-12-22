import som_lab, numpy as np
X, Xz, y = som_lab.load_iris()
seeds = list(range(1, 13))  # 12 seeds, includes 42
rows_a, rows_b = [], []
for s in seeds:
    Wb, _ = som_lab.train_som(Xz, seed=s)
    rb = som_lab.evaluate(Xz, Wb, y, 8, 5)
    Wa, _ = som_lab.train_som(Xz, alpha=(0.7, 0.01), seed=s)
    ra = som_lab.evaluate(Xz, Wa, y, 8, 5)
    rows_b.append((s, rb['qe'], rb['te'], rb['purity'], rb['nodes_used']))
    rows_a.append((s, ra['qe'], ra['te'], ra['purity'], ra['nodes_used']))
print("seed | a=0.5: qe te pur nu | a=0.7: qe te pur nu")
for b, a in zip(rows_b, rows_a):
    print(b[0], f"{b[1]:.4f} {b[2]:.4f} {b[3]:.4f} {b[4]:2d} | {a[1]:.4f} {a[2]:.4f} {a[3]:.4f} {a[4]:2d}")
tb = np.array([r[2] for r in rows_b]); ta = np.array([r[2] for r in rows_a])
print("mean TE a=0.5:", round(tb.mean(), 4), " a=0.7:", round(ta.mean(), 4))
print("mean diff (0.7-0.5):", round((ta-tb).mean(), 4), " per-seed diffs:", np.round(ta-tb, 4))
print("seeds 0.7 higher:", int((ta>tb).sum()), " equal:", int((ta==tb).sum()), " lower:", int((ta<tb).sum()))
qb = np.array([r[1] for r in rows_b]); qa = np.array([r[1] for r in rows_a])
print("mean QE:", round(qb.mean(), 4), round(qa.mean(), 4))
pb = np.array([r[3] for r in rows_b]); pa = np.array([r[3] for r in rows_a])
print("mean purity:", round(pb.mean(), 4), round(pa.mean(), 4))
nu = np.array([r[4] for r in rows_b]); na = np.array([r[4] for r in rows_a])
print("mean nodes_used:", nu.mean(), na.mean())
# prediction check: mean TE over 6 seeds > 0.0267?
print("first 6 seeds mean TE a=0.7:", round(ta[:6].mean(), 4), " baseline mean:", round(tb[:6].mean(), 4))