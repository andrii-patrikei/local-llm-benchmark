import numpy as np, som_lab
X, Xz, y = som_lab.load_iris()
rows, cols = 8, 5

for seed in range(5):
    q1 = som_lab.evaluate(Xz, som_lab.train_som(Xz, seed=seed)[0], y, rows, cols)["qe"]
    q2 = som_lab.evaluate(Xz, som_lab.train_som(Xz, seed=seed, steps=20000)[0], y, rows, cols)["qe"]
    print(f"seed {seed}: QE 10k {q1:.4f}  20k {q2:.4f}")
