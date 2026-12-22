import numpy as np, som_lab
X, Xz, y = som_lab.load_iris()
res = {}
for steps in (5000, 10000):
    rows = []
    for s in range(20):
        W, _ = som_lab.train_som(Xz, steps=steps, seed=s)
        ev = som_lab.evaluate(Xz, W, y, 8, 5)
        rows.append((s, ev['qe'], ev['te'], ev['purity'], ev['nodes_used']))
    res[steps] = rows

for steps in (5000, 10000):
    qe = np.array([r[1] for r in res[steps]])
    te = np.array([r[2] for r in res[steps]])
    pu = np.array([r[3] for r in res[steps]])
    nu = np.array([r[4] for r in res[steps]])
    print(f"steps={steps}: QE mean {qe.mean():.4f} TE mean {te.mean():.4f} purity mean {pu.mean():.4f} nodes mean {nu.mean():.2f}")

q5, q10 = np.array([r[1] for r in res[5000]]), np.array([r[1] for r in res[10000]])
p5, p10 = np.array([r[3] for r in res[5000]]), np.array([r[3] for r in res[10000]])
t5, t10 = np.array([r[2] for r in res[5000]]), np.array([r[2] for r in res[10000]])
print("purity 5k >0.95 count:", int((p5>0.95).sum()), "of 20")
print("mean purity 5k:", p5.mean(), "mean purity 10k:", p10.mean())
# per-seed comparison, majority "comparable": purity within 0.02 and QE within 0.02 of 10k
close_p = int((np.abs(p5-p10)<=0.02).sum()); close_q = int((np.abs(q5-q10)<=0.02).sum())
both = int(((np.abs(p5-p10)<=0.02)&(np.abs(q5-q10)<=0.02)).sum())
print("seeds comparable (purity diff<=0.02):", close_p, "; QE diff<=0.02:", close_q, "; both:", both)
print("per-seed diffs purity (5k-10k):", np.round(p5-p10,3))
print("per-seed diffs QE:", np.round(q5-q10,3))
print("per-seed diffs TE:", np.round(t5-t10,3))
print("purity 5k per seed:", np.round(p5,3))