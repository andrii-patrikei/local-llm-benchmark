import som_lab, numpy as np
X, Xz, y = som_lab.load_iris()
W, info = som_lab.train_som(Xz, seed=42)
ev = som_lab.evaluate(Xz, W, y, 8, 5)
print("QE", ev["qe"], "TE", ev["te"], "nodes_used", ev["nodes_used"], "purity", ev["purity"])