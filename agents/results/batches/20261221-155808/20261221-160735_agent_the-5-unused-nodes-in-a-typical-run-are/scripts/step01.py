import som_lab, numpy as np
X, Xz, y = som_lab.load_iris()
W, info = som_lab.train_som(Xz, seed=42)
ev = som_lab.evaluate(Xz, W, y, 8, 5)
print({k: ev[k] for k in ev})
bmu = som_lab.node_species(Xz, W, y)
print("unique BMU nodes:", len(np.unique(bmu)), "of", 8*5)
