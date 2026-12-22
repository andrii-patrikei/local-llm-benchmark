import som_lab, numpy as np
X, Xz, y = som_lab.load_iris()
print(X.shape, Xz.shape, np.unique(y, return_counts=True))
W, info = som_lab.train_som(Xz)
ev = som_lab.evaluate(Xz, W, y, 8, 5)
print(ev)
print(info.keys())