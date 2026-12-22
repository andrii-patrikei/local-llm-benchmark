import som_lab as som
import numpy as np

X, Xz, y = som.load_iris()

used = []
for s in range(10, 20):
    W2, _ = som.train_som(Xz, rows=7, cols=3, seed=s)
    r2 = som.evaluate(Xz, W2, y, 7, 3)
    used.append(r2["nodes_used"])
print("7x3 used seeds 10-19:", used)
print("min used =", min(used), "> 14.7 ?", all(u > 14.7 for u in used))

# purity side check at baseline and 7x3 (a few seeds)
Wb,_ = som.train_som(Xz, seed=42)
rb = som.evaluate(Xz, Wb, y, 8, 5)
pur = []
for s in range(10):
    W2,_ = som.train_som(Xz, rows=7, cols=3, seed=s)
    pur.append(som.evaluate(Xz, W2, y, 7, 3)["purity"])
print("baseline purity (seed42, 8x5): %.4f, QE %.4f" % (rb["purity"], rb["qe"]))
print("7x3 purity seeds 0-9: mean %.4f, range %.4f-%.4f" % (np.mean(pur), min(pur), max(pur)))
