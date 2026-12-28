import numpy as np, som_lab as sl
X, Xz, y = sl.load_iris()
print("shapes", X.shape, Xz.shape, len(y))
W, info = sl.train_som(Xz, seed=42)
print("baseline", sl.evaluate(Xz, W, y, 8, 5))
