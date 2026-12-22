import som_lab, numpy as np
X, Xz, y = som_lab.load_iris()
# bit-identical weights check for a couple seeds
for seed in [0, 3, 9]:
    Wd,_ = som_lab.train_som(Xz, seed=seed, init="data")
    Wn,_ = som_lab.train_som(Xz, seed=seed, init="normal")
    print(seed, "weights bit-identical:", np.array_equal(Wd, Wn))
# seed 42 comparison too
Wd,_ = som_lab.train_som(Xz, seed=42, init="data")
Wn,_ = som_lab.train_som(Xz, seed=42, init="normal")
evd = som_lab.evaluate(Xz, Wd, y, 8, 5); evn = som_lab.evaluate(Xz, Wn, y, 8, 5)
print("seed42 identical:", np.array_equal(Wd, Wn), evd["te"], evn["te"])
# per-seed: how many seeds have TE(normal) < 0.0267?
te = [0.0267, 0.0, 0.0133, 0.04, 0.0067, 0.0, 0.0067, 0.02, 0.0467, 0.0]
print("seeds with TE < 0.0267:", sum(t < 0.0267 for t in te), "of 10; seeds equal/above:", sum(t >= 0.0267 for t in te))