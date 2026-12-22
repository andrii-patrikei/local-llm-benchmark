import som_lab as som
import numpy as np

# Baseline reproduction
X, Xz, y = som.load_iris()
W, info = som.train_som(Xz, seed=42)
r = som.evaluate(Xz, W, y, 8, 5)
print("baseline:", r, "qe=%.4f te=%.4f" % (r["qe"], r["te"]))

# 7x3 grid, seeds 0-9
used73, qe73, te73 = [], [], []
for s in range(10):
    W2, _ = som.train_som(Xz, rows=7, cols=3, seed=s)
    r2 = som.evaluate(Xz, W2, y, 7, 3)
    used73.append(r2["nodes_used"]); qe73.append(r2["qe"]); te73.append(r2["te"])
    print("seed", s, "7x3 used", r2["nodes_used"], "qe %.4f te %.4f" % (r2["qe"], r2["te"]))

# 8x5 same seeds for comparison
used85 = []
for s in range(10):
    W3, _ = som.train_som(Xz, seed=s)
    r3 = som.evaluate(Xz, W3, y, 8, 5)
    used85.append(r3["nodes_used"])
print("8x5 used seeds0-9:", used85)

print("mean used 7x3 = %.2f, mean util = %.4f, thr 0.70*21=%.1f" % (np.mean(used73), np.mean(used73)/21, 0.70*21))
print("mean used 8x5 = %.2f, mean util = %.4f" % (np.mean(used85), np.mean(used85)/40))
print("baseline seed42 util = 35/40 =", 35/40)
