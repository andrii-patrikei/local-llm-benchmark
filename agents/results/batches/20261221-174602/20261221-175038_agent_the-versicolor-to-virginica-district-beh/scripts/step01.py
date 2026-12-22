import som_lab, numpy as np
X, Xz, y = som_lab.load_iris()
W, info = som_lab.train_som(Xz, seed=42)
ev = som_lab.evaluate(Xz, W, y, 8, 5)
print({k: ev[k] for k in ('qe','te','nodes_used','purity')})
print("feature cols:", X.shape, y[:3])