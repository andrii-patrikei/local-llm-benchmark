import numpy as np, som_lab
X, Xz, y = som_lab.load_iris()
print("shapes", Xz.shape, y.shape)
W, info = som_lab.train_som(Xz, seed=42)
print("benchmark", som_lab.evaluate(Xz, W, y, 8, 5))
print(info["W0"].flatten()[:5], info["W0"].flatten()[-5:])
