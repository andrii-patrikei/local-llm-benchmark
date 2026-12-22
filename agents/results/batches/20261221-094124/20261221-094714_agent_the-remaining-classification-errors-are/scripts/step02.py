import som_lab, inspect, numpy as np
X, Xz, y = som_lab.load_iris()
W, info = som_lab.train_som(Xz, seed=42)
res = som_lab.evaluate(Xz, W, y, 8, 5)
print("baseline seed42:", res)
print(inspect.getsource(som_lab.purity))
print(inspect.getsource(som_lab.node_species))
print("species:", sorted(set(y)))