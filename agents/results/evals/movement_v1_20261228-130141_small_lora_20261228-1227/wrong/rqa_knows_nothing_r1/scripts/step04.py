import movement_lab as ml, numpy as np
X, y, child = ml.load("rqa")
def nn_cluster(Ztr, Zte, seed):
    d = np.abs(Ztr[:, None] - Zte[None]).sum(2)
    idx = np.argsort(d)
    return idx[0]
def nn_hits_debug(Ztr, Zte, seed):
    g = nn_cluster(Ztr, Zte, seed)
    print("g type", type(g), "min", g.min(), "max", g.max())
    return ml.hits(g.tolist(), Zte, y, y)
print("baseline mean", ml.score(ml.robust_map, seeds=range(3))['mean'])
for s in range(5):
    print(s, nn_hits_debug(X, X, s))
    print("fold k=0", ml.hits(nn_cluster(X, X, 0).tolist(), X, y, y))
    print("fold k=1", ml.hits(nn_cluster(X, X, 1).tolist(), X, y, y))
    print("fold k=2", ml.hits(nn_cluster(X, X, 2).tolist(), X, y, y))
