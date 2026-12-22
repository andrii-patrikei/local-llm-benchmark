import som_lab, numpy as np
X, Xz, y = som_lab.load_iris()
res = {}
for alpha_start in (0.5, 0.3):
    alpha = (alpha_start, 0.01)
    rows = []
    for seed in range(10):
        W, _ = som_lab.train_som(Xz, alpha=alpha, seed=seed)
        ev = som_lab.evaluate(Xz, W, y, 8, 5)
        rows.append((ev["qe"], ev["te"], ev["purity"], ev["nodes_used"]))
    res[alpha_start] = rows
    qe = np.array([r[0] for r in rows]); te = np.array([r[1] for r in rows]); pu = np.array([r[2] for r in rows])
    nu = np.array([r[3] for r in rows])
    print(f"alpha_start={alpha_start}: mean QE={qe.mean():.4f} (min {qe.min():.4f}, max {qe.max():.4f}), "
          f"mean TE={te.mean():.4f}, mean purity={pu.mean():.4f} (min {pu.min():.4f}), "
          f"nodes used mean={nu.mean():.1f} ({sorted(set(nu.tolist()))})")
qe05, qe03 = np.array([r[0] for r in res[0.5]]), np.array([r[0] for r in res[0.3]])
print("paired QE diff (0.3 - 0.5): mean", (qe03-qe05).mean(), "min", (qe03-qe05).min(), "max", (qe03-qe05).max())
print("QE<0.3706 count at alpha=0.3:", int((qe03<0.3706).sum()), "/10; baseline seed42 QE=0.37062577")