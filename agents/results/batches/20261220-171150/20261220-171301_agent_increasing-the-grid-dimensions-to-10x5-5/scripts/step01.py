import numpy as np, som_lab
X, Xz, y = som_lab.load_iris()
W, info = som_lab.train_som(Xz, rows=8, cols=5, seed=42)
res = som_lab.evaluate(Xz, W, y, 8, 5)
print("baseline:", {k: res[k] for k in ["qe","te","nodes_used","nodes_total","purity"]})
# species counts
import collections
print(collections.Counter(y))