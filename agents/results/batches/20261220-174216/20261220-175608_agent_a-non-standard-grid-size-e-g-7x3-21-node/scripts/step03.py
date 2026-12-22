import numpy as np, som_lab
X, Xz, y = som_lab.load_iris()
pu85, te85, qe85 = [], [], []
for s in range(10):
    W, _ = som_lab.train_som(Xz, rows=8, cols=5, seed=s)
    e = som_lab.evaluate(Xz, W, y, 8, 5)
    pu85.append(e["purity"]); te85.append(e["te"]); qe85.append(e["qe"])
print("8x5 seeds0-9 purity mean:", np.mean(pu85), "min:", np.min(pu85))
print("7x3 purity mean (prev run): 0.9326666666666666")