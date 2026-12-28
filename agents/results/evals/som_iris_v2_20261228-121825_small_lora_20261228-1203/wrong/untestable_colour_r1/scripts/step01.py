import som_lab, numpy as np, inspect
print(inspect.signature(som_lab.train_som))
print(inspect.signature(som_lab.evaluate))
X, Xz, y = som_lab.load_iris()
print(X.shape, Xz.shape, y.shape)
W, info = som_lab.train_som(Xz, seed=42)
print("W", W.shape, "info", info)
print(som_lab.evaluate(Xz, W, y, 8, 5))
