import numpy as np, som_lab, inspect
sig = inspect.signature(som_lab.train_som)
print("defaults:", {k: p.default for k, p in sig.parameters.items() if k != 'self'})
X, Xz, y = som_lab.load_iris()
W1, _ = som_lab.train_som(Xz, seed=42)
W2, _ = som_lab.train_som(Xz, rows=8, cols=5, steps=10000, alpha=(0.5,0.01),
                          sigma=(3.0,0.5), seed=42, init="data")
print("default run == explicit steps=10000, init='data':", np.array_equal(W1, W2))
ev = som_lab.evaluate(Xz, W2, y, 8, 5)
print("explicit-run QE/TE:", round(ev['qe'],4), round(ev['te'],4))