import numpy as np, som_lab
X, Xz, y = som_lab.load_iris()
print("Xz", Xz.shape)
W, info = som_lab.train_som(Xz, seed=0, alpha=(0.013,0.013), sigma=(1.0,1.0), steps=2000)
print("W shape", W.shape, "info", info)
print("evaluate", som_lab.evaluate(Xz, W, y, 8, 5))
