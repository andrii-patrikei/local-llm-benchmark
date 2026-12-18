import numpy as np, som_lab
X, Xz, y = som_lab.load_iris()
rows, cols = 8, 5

W, _ = som_lab.train_som(Xz, seed=42)
b = som_lab.node_species(Xz, W, y)
nodes = sorted(set(int(k) for k in b[y == "setosa"]))
print("setosa nodes:", nodes)
print("grid rows:", sorted({k // cols for k in nodes}), " grid columns:", sorted({k % cols for k in nodes}))
