import numpy as np, som_lab
X, Xz, y = som_lab.load_iris()
rows, cols = 8, 5

bad = []
for seed in range(20):
    b = som_lab.node_species(Xz, som_lab.train_som(Xz, seed=seed)[0], y)
    s = set(int(k) for k in b[y == "setosa"]); o = set(int(k) for k in b[y != "setosa"])
    print(f"seed {seed}: mixed setosa nodes = {sorted(s & o)}")
    if s & o: bad.append(seed)
print("seeds with a mixed setosa node:", bad, f"({20 - len(bad)}/20 seeds clean)")
