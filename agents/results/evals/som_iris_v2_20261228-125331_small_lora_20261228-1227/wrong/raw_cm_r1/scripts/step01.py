import som_lab, inspect, numpy as np
print(inspect.signature(som_lab.train_som))
print(inspect.signature(som_lab.evaluate))
X, Xz, y = som_lab.load_iris()
print(X.shape, Xz.shape, y[:5])
W, info = som_lab.train_som(Xz, seed=42)
print("W", W.shape)
print(som_lab.evaluate(Xz, W, y, 8, 5))
print(som_lab.evaluate(X, W, y, 8, 5))
