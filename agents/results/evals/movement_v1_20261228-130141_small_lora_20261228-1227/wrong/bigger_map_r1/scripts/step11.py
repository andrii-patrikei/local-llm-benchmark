import movement_lab as ml, numpy as np
print("baseline robust_map seed1", ml.score(ml.robust_map, seeds=(1,)))
X, y, child = ml.load("rqa")
def hits_manual(cluster, ytr, yte):
    return np.mean([name_groups(cluster[0], ytr)[int(gte)] == yte for gte, cluster in zip(yte, cluster)])
def score_manual(cluster, sets, seed):
    def work(s):
        Xs, ys = ml.load(s)
        tr = np.setdiff1d(np.arange(len(ys)), np.setdiff1d(np.arange(len(ys)), np.where(ml.folds(ys[2], seed, 9) == 0)[0]))  # simplified? Use folds properly
        # Use provided folds via loop
    return {}
