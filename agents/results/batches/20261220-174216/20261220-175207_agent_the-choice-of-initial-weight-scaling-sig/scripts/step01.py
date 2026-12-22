import numpy as np, som_lab
X, Xz, y = som_lab.load_iris()
W, info = som_lab.train_som(Xz, seed=42)
ev = som_lab.evaluate(Xz, W, y, 8, 5)
print({k: ev[k] for k in ['qe','te','nodes_used','nodes_total','purity']})
import inspect
src = inspect.getsource(som_lab.initial_weights)
print(src[:1200])