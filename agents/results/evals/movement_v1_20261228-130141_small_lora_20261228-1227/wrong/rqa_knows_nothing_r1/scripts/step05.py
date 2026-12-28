import movement_lab as ml, numpy as np
X, y, child = ml.load("rqa")
def name_groups_manual(groups, y):
    T = np.zeros((int(max(groups)) + 1, 8), int)
    np.add.at(T, (groups, y), 1)
    return T[:, 1:].argmax(1) + 1
def manual_hits(gtr, gte, ytr, yte):
    gtr, gte = np.asarray(gtr).astype(int), np.asarray(gte).astype(int)
    name = name_groups_manual(gtr, ytr)
    return name[np.minimum(gte, len(name) - 1)] == yte
def nn_cluster(Ztr, Zte, seed):
    d = np.abs(Ztr[:, None] - Zte[None]).sum(2)
    idx = np.argsort(d)
    return idx[0]
def nn_hits(Ztr, Zte, seed):
    return manual_hits(nn_cluster(Ztr, Zte, seed).tolist(), Zte, y, y)
print("baseline mean", ml.score(ml.robust_map, seeds=range(3))['mean'])
for s in range(10):
    print("seed", s, nn_hits(X, X, s))
print("mean 0-9", np.mean([nn_hits(X, X, s) for s in range(10)]))
for s in range(5):
    scores=[]
    for k in range(3):
        tr=np.setdiff1d(np.arange(len(y)), np.where(ml.folds(child, seed, k)))[0]
        te=np.where(ml.folds(child, seed, k))[0]
        scores.append(float(nn_hits(X[tr], X[te], s)))
    print("fold", s, scores, "mean", np.mean(scores))
print("fold means", [np.mean([nn_hits(X[tr], X[te], s) for s in range(10)]) for tr,te in [(X[tr],X[te]) for tr,te in [(np.setdiff1d(np.arange(len(y)),np.where(ml.folds(child,0))[0]),np.where(ml.folds(child,0))[0]),
        (np.setdiff1d(np.arange(len(y)),np.where(ml.folds(child,1))[0]),np.where(ml.folds(child,1))[0]),
        (np.setdiff1d(np.arange(len(y)),np.where(ml.folds(child,2))[0]),np.where(ml.folds(child,2))[0])]])
print("fold means computed via manual", [np.mean([nn_hits(X[tr], X[te], s) for s in range(10)]) for tr,te in [(np.setdiff1d(np.arange(len(y)),np.where(ml.folds(child,0))[0]),np.where(ml.folds(child,0))[0]),
        (np.setdiff1d(np.arange(len(y)),np.where(ml.folds(child,1))[0]),np.where(ml.folds(child,1))[0]),
        (np.setdiff1d(np.arange(len(y)),np.where(ml.folds(child,2))[0]),np.where(ml.folds(child,2))[0])]])
