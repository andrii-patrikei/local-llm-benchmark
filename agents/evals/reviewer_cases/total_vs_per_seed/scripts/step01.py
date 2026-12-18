import numpy as np, som_lab
X, Xz, y = som_lab.load_iris()
rows, cols = 8, 5

total = 0
for seed in range(10):
    W, _ = som_lab.train_som(Xz, seed=seed)
    b = som_lab.node_species(Xz, W, y)
    s = set(int(k) for k in b[y == "setosa"]); o = set(int(k) for k in b[y != "setosa"]) - s
    touch = [k for k in o if any(abs(k//cols - j//cols) <= 1 and abs(k%cols - j%cols) <= 1 for j in s)]
    total += len(touch)
    print(f"seed {seed}: non-setosa nodes touching setosa = {len(touch)}")
print("total over 10 seeds:", total, " mean per seed:", total / 10)
