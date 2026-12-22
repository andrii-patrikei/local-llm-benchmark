import som_lab, numpy as np, inspect
X, Xz, y = som_lab.load_iris()
W, info = som_lab.train_som(Xz, seed=42)
res = som_lab.evaluate(Xz, W, y, 8, 5)
print("baseline:", {k: round(v,4) if isinstance(v,float) else v for k,v in res.items()})
print(inspect.getsource(som_lab.initial_weights)[:1200])