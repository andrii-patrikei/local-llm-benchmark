import numpy as np, som_lab, inspect
X, Xz, y = som_lab.load_iris()
y = np.asarray(y)
print("species:", np.unique(y, return_counts=True))
W, info = som_lab.train_som(Xz, seed=42)
ev = som_lab.evaluate(Xz, W, y, 8, 5)
print("baseline:", {k: (round(v,4) if isinstance(v,float) else v) for k,v in ev.items()})