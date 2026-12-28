import som_lab, numpy as np
X, Xz, y = som_lab.load_iris()
W, info = som_lab.train_som(Xz, seed=42)
print(som_lab.evaluate(Xz, W, y, 8, 5))
print("shape check", X.shape, Xz.shape, y.shape)
