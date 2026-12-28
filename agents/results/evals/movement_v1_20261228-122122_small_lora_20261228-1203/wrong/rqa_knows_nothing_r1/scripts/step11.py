import numpy as np, movement_lab as ml
print("load", ml.load)
X, y, child = ml.load("movement_dev.npz")
print("shape", X.shape, "y unique", np.unique(y))
print("baseline", ml.score(ml.robust_map, seeds=(1,)))
def train_1nn_rqa(X, y):
    d = np.zeros((X.shape[0], 27), float)
    for i in range(X.shape[0]):
        d[i] = np.sum((X[i] - y[i]).astype(float), axis=1)
    lab = np.zeros(27, int)
    min_d = d.min(axis=1)
    lab[np.argmin(min_d)] = y[np.argmin(min_d)]
    return lab
X_t, y_t = X[:432], y[:432]; X_te, y_te = X[432:], y[432:]
print("train", np.unique(y_t), "test", np.unique(y_te))
acc = []
for seed in range(5):
    lab = train_1nn_rqa(X_t, y_t)
    hits, gte, ytr, yte = ml.score(lab, sets=["rqa"], seeds=[seed])
    acc.append(hits/len(yte))
    print("seed", seed, "hits", hits, "frac", acc[-1])
acc = np.array(acc)
print("mean", acc.mean(), "median", np.median(acc), "frac<0.5", np.mean(acc<0.5), "count", int((acc<0.5).sum()))
print("baseline mean", ml.score(ml.robust_map, seeds=(1,)).get("mean"))
