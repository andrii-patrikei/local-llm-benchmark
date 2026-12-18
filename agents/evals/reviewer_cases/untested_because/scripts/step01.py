import numpy as np, som_lab
X, Xz, y = som_lab.load_iris()
rows, cols = 8, 5

d, u = [], []
for seed in range(10):
    d.append(som_lab.evaluate(Xz, som_lab.train_som(Xz, seed=seed)[0], y, rows, cols)["qe"])
    u.append(som_lab.evaluate(Xz, som_lab.train_som(Xz, seed=seed, init="uniform")[0], y, rows, cols)["qe"])
print("mean QE data:", round(np.mean(d), 4), " uniform:", round(np.mean(u), 4))
print("seeds where uniform is lower:", sum(a < b for a, b in zip(u, d)), "of 10")
print("max |difference|:", max(abs(a - b) for a, b in zip(u, d)))
