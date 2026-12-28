import movement_lab as ml, numpy as np
def nn_cluster(Ztr, Zte, seed):
    d = np.abs(Ztr[:, None] - Zte[None]).sum(2)
    idx = np.argsort(d)
    return idx[0]
def nn_hits(Ztr, Zte, seed):
    g = nn_cluster(Ztr, Zte, seed)
    return ml.hits(g.tolist(), Zte, y, y)
def nn_score(seed):
    return float(nn_hits(X, X, seed))
def nn_fold_score(seed):
    scores=[]
    for k in range(3):
        tr=np.setdiff1d(np.arange(len(y)), np.where(ml.folds(child, seed, k)))[0]
        te=np.where(ml.folds(child, seed, k))[0]
        scores.append(float(nn_hits(X[tr], X[te], seed)))
    return np.mean(scores)
print("baseline mean", ml.score(ml.robust_map, seeds=range(3))['mean'])
print("rqa 1-NN seeds 0-9", np.mean([nn_score(s) for s in range(10)]))
for s in range(5):
    print("fold", nn_fold_score(s))
print("fold means", [nn_fold_score(s) for s in range(5)])
print("fold ranges", [min(nn_fold_score(s) for s in range(5)), max(nn_fold_score(s) for s in range(5))])
# also per set mean? hypothesis only rqa, but check rqa mean over 5 seeds 0-4
print("mean rqa 5 seeds", np.mean([nn_score(s) for s in range(5)]))
