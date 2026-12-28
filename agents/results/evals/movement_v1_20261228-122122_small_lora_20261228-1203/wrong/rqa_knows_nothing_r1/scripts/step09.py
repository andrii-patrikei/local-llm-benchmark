import numpy as np
from movement_lab import load, standardize, score, load as load2
X, y, child = load2("movement_dev.npz")
print("n", X.shape, "y unique", np.unique(y))
# baseline check
print("baseline score", score(robust_map, seeds=(1,)))
# 1-NN rqa Manhattan on standardized features
# train: compute distances to true tasks, assign nearest (ties lower task index)
def train_1nn_rqa(X, y):
    d = np.zeros((X.shape[0], 27), dtype=float)
    for i in range(X.shape[0]):
        d[i] = np.sum((X[i] - y[i]).astype(float), axis=1)
    lab = np.zeros(27, int)
    min_d = d.min(axis=1)
    lab[np.argmin(min_d)] = y[np.argmin(min_d)]
    return lab
X_t, y_t = X[:432], y[:432]
X_te, y_te = X[432:], y[432:]
print("train labels", np.unique(y_t), "test labels", np.unique(y_te))
# test 5 seeds
seeds = list(range(5))
acc = []
for seed in seeds:
    lab = train_1nn_rqa(X_t, y_t)
    hits, gte, ytr, yte = score(lab, sets=["rqa"], seeds=[seed])
    acc.append(hits/len(yte))
    print(f"seed {seed} train hits {hits}/{len(yte)} frac {acc[-1]:.4f}")
    # also print first few distances for sanity
    print("train dists min", min_d, "max", d.max(axis=1), "mean", d.mean(axis=1))
acc = np.array(acc)
print("mean rqa 1-NN", acc.mean(), "median", np.median(acc), "frac<0.5", np.mean(acc<0.5))
print("per seed count <0.5:", int((acc<0.5).sum()), "/5")
print("baseline mean", score(robust_map, seeds=(1,)).get("mean"))
