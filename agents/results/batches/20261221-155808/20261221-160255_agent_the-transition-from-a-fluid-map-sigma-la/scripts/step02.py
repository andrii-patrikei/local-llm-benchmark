import numpy as np, som_lab
X, Xz, y = som_lab.load_iris()
W, info = som_lab.train_som(Xz, seed=42)
d2 = som_lab.distances(Xz, W)
res = som_lab.evaluate(Xz, W, y, 8, 5)
print("QE", round(res["qe"],4), "TE", round(res["te"],4), "nodes", res["nodes_used"], "purity", round(res["purity"],4))