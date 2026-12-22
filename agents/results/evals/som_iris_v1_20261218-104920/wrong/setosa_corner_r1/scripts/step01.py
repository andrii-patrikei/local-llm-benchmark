import som_lab, numpy as np
X, Xz, y = som_lab.load_iris()
W, info = som_lab.train_som(Xz, seed=42)
res = som_lab.evaluate(Xz, W, y, 8, 5)
print(res)
print(np.unique(y, return_counts=True))