import numpy as np, som_lab
X, Xz, y = som_lab.load_iris()
rows, cols = 8, 5

def cheb(a, b):
    return abs(a//cols - b//cols) + abs(a%cols - b%cols)
for seed in range(5):
    W, _ = som_lab.train_som(Xz, seed=seed)
    b = som_lab.node_species(Xz, W, y)
    s = set(int(k) for k in b[y == "setosa"]); o = set(int(k) for k in b[y != "setosa"])
    so, oo = s - o, o - s
    print(f"seed {seed}: min distance setosa-only -> other-only = {min(cheb(p, q) for p in so for q in oo)}")
