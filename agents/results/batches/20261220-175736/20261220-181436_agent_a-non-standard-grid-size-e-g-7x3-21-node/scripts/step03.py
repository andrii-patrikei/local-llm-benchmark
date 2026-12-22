import numpy as np, som_lab
X, Xz, y = som_lab.load_iris()
used = []
for s in range(10, 20):
    W, info = som_lab.train_som(Xz, rows=7, cols=3, seed=s)
    ev = som_lab.evaluate(Xz, W, y, 7, 3)
    used.append(ev['nodes_used'])
print("seeds 10-19, 7x3 used:", used, "mean", np.mean(used), "util", np.mean(used)/21)
