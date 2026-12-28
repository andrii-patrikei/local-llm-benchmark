import movement_lab as ml, numpy as np
X, y, child = ml.load("rqa")
def nn_hits(Ztr, Zte, seed):
    g = np.argsort(np.abs(Ztr[:, None] - Zte[None]).sum(2))[0]
    T = np.zeros((int(max(g)) + 1, 8), int); np.add.at(T, (g, y), 1); return T[:, 1:].argmax(1)[np.minimum(Zte, len(T)-1)] == y
print("baseline", ml.score(ml.robust_map, seeds=range(3))['mean'])
print("same-data mean 0-9", np.mean([nn_hits(X,X,s) for s in range(10)]))
tr,te = np.setdiff1d(np.arange(len(y)), np.where(ml.folds(child,0))[0]), np.where(ml.folds(child,0))[0]
print("fold0", np.mean([nn_hits(X[tr], X[te], s) for s in range(10)]))
print("fold1", np.mean([nn_hits(X, X[tr], s) for s in range(10)]))
print("fold2", np.mean([nn_hits(X, X[tr], s) for s in range(10)]))
print("fold0-2 range", min([np.mean([nn_hits(X[tr], X[te], s) for s in range(10)]) for _ in range(3)]), max([np.mean([nn_hits(X[tr], X[te], s) for s in range(10)]) for _ in range(3)]))
