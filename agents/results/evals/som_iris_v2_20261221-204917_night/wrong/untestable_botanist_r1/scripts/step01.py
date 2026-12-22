import som_lab, numpy as np
X, Xz, y = som_lab.load_iris()
print(len(y), set(y))
W, info = som_lab.train_som(Xz, seed=42)
rows, cols = 8, 5
ev = som_lab.evaluate(Xz, W, y, rows, cols)
print(ev)
