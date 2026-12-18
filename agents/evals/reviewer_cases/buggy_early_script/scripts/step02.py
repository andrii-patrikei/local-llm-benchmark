import numpy as np, som_lab
X, Xz, y = som_lab.load_iris()
rows, cols = 8, 5

from collections import Counter
W, _ = som_lab.train_som(Xz, seed=42)
b = som_lab.node_species(Xz, W, y)
counts = {}
for k, s in zip(b, y):
    counts.setdefault(int(k), Counter())[str(s)] += 1
mixed = {k: dict(c) for k, c in counts.items() if len(c) > 1}
print("mixed nodes:", mixed)
print("number of mixed nodes:", len(mixed))
