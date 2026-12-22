import som_lab, inspect, numpy as np
# Baseline reproduction + inspect relevant functions
W, info = som_lab.train_som(*som_lab.load_iris()[1:2] if False else som_lab.load_iris()[1], seed=42)
X, Xz, y = som_lab.load_iris()
W, info = som_lab.train_som(Xz, seed=42)
res = som_lab.evaluate(Xz, W, y, 8, 5)
print("baseline seed42:", res)
print(inspect.getsource(som_lab.purity))
print(inspect.getsource(som_lab.node_species))
print("species:", set(y))