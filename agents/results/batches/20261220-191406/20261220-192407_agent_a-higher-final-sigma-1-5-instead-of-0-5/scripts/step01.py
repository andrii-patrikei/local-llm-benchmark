import som_lab, inspect, numpy as np
print(inspect.getsource(som_lab.evaluate))
print(inspect.getsource(som_lab.purity))
X, Xz, y = som_lab.load_iris()
W, info = som_lab.train_som(Xz, seed=42)
r = som_lab.evaluate(Xz, W, y, 8, 5)
print("baseline:", r)