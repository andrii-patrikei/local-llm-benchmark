import som_lab, numpy as np
X, Xz, y = som_lab.load_iris()

# Baseline check
W, info = som_lab.train_som(Xz, rows=8, cols=5, steps=10000, seed=42)
ev = som_lab.evaluate(Xz, W, y, 8, 5)
print("baseline:", {k: ev[k] for k in ['qe','te','nodes_used','nodes_total','purity']})
print("qe round4:", round(ev['qe'],4), "te round4:", round(ev['te'],4))

# 7x3 grid, seeds 0-9
used = []
qe, te, pur = [], [], []
for s in range(10):
    W, info = som_lab.train_som(Xz, rows=7, cols=3, steps=10000, seed=s)
    ev = som_lab.evaluate(Xz, W, y, 7, 3)
    used.append(ev['nodes_used'])
    qe.append(ev['qe']); te.append(ev['te']); pur.append(ev['purity'])
used = np.array(used)
print("7x3 nodes_used per seed:", used.tolist())
print("mean used:", used.mean(), "frac:", used.mean()/21)
print("threshold 0.70*21 =", 0.70*21, "mean > thr?", used.mean() > 14.7)
print("seeds with mean>thr:", int((used.mean()>14.7)), "per-seed above thr:", int((used>14.7).sum()), "/10")
print("QE mean:", np.mean(qe), "TE mean:", np.mean(te), "purity mean:", np.mean(pur))
print("baseline frac: 35/40 =", 35/40)