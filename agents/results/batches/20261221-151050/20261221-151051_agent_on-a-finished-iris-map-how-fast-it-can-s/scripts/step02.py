import som_lab, numpy as np
X, Xz, y = som_lab.load_iris()
W, info = som_lab.train_som(Xz, seed=42)
r = som_lab.evaluate(Xz, W, y, 8, 5)
print(r)
print("QE", round(r["qe"],4), "TE", round(r["te"],4), "used", r["nodes_used"])