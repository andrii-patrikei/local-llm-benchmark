import numpy as np, som_lab as som

X, Xz, y = som.load_iris()
W, info = som.train_som(Xz, seed=42)
ev = som.evaluate(Xz, W, y, 8, 5)
print("baseline:", {k: round(v,4) if isinstance(v,float) else v for k,v in ev.items()})
print("species:", sorted(set(y)))
print("petal length range raw:", X[:,2].min(), X[:,2].max())
