import movement_lab as ml, numpy as np
print("baseline robust_map", ml.score(ml.robust_map, seeds=(1,)))
print("SETS", ml.SETS)
X, y, child = ml.load("rqa")
print("shape", X.shape, "unique tasks", np.unique(y), "counts", {v:int((y==v).sum()) for v in np.unique(y)})
mu, sd = X.mean(0), X.std(0, ddof=1)
print("means range", mu.min(), mu.max(), "sd range", sd.min(), sd.max(), "zero sd count", int((sd==0).sum()))
def nn_cluster(Ztr, Zte, seed):
    d = np.abs(Ztr[:, None] - Zte[None]).sum(2)
    idx = np.argsort(d)
    # tie: first argmin
    return idx[0]
def nn_hits(Ztr, Zte, seed):
    g = nn_cluster(Ztr, Zte, seed)
    return ml.hits(g, Zte, y, y)
def nn_score(seed):
    return float(nn_hits(X, X, seed))
for s in range(10):
    print(s, nn_score(s))
print("mean 0-9", np.mean([nn_score(s) for s in range(10)]), "median", np.median([nn_score(s) for s in range(10)]))
# folded version: train/tr test splits
def nn_fold_score(seed):
    scores=[]
    for k in range(3):
        tr=np.setdiff1d(np.arange(len(y)), np.where(ml.folds(child, seed, k)))[0]
        te=np.where(ml.folds(child, seed, k))[0]
        scores.append(float(nn_hits(X[tr], X[te], seed)))
    return np.mean(scores)
for s in range(5):
    print("fold", nn_fold_score(s))
print("fold means", [nn_fold_score(s) for s in range(5)])
