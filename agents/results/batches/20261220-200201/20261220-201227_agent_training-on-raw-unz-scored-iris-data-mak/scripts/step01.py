import som_lab, inspect, numpy as np
print([n for n in dir(som_lab) if not n.startswith('_')])
print(inspect.signature(som_lab.train_som))
X, Xz, y = som_lab.load_iris()
print(X.shape, Xz.shape, np.unique(y, return_counts=True))
print("X var:", np.round(X.var(axis=0),4), "Xz var:", np.round(Xz.var(axis=0),4))
W, info = som_lab.train_som(Xz, seed=42)
ev = som_lab.evaluate(Xz, W, y, 8, 5)
print("baseline seed42:", {k: (round(v,4) if isinstance(v,float) else v) for k,v in ev.items()})