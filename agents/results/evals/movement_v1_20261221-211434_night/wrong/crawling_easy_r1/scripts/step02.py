import numpy as np, movement_lab as ml
print("baseline:", ml.score(ml.robust_map, seeds=(1,)))
X,y,ch = ml.load("spectr")
print("shape", X.shape, "children", len(set(ch)), "y counts", np.bincount(y))
print("y values", np.unique(y), "TASKS", ml.TASKS)
f = ml.folds(ch, 1)
print("fold sizes", [len(x) for x in f], "crawl per fold", [int((y[x]==2).sum()) for x in f])