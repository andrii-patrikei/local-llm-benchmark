import numpy as np, som_lab
X, Xz, y = som_lab.load_iris()
rows, cols = 8, 5

from collections import Counter
W, _ = som_lab.train_som(Xz, seed=42)
b = som_lab.node_species(Xz, W, y)
sp = np.unique(y)
counts = {}
for k, s, lab in zip(b, y, sp):
    counts.setdefault(int(k), Counter())[lab] += 1
print("mixed nodes:", {k: dict(c) for k, c in counts.items() if len(c) > 1})
