import movement_lab as ml, numpy as np
print(ml.name_groups.__doc__)
print(ml.name_groups.__code__.co_varnames)
X,y,_ = ml.load('spectr')
lab,_ = ml.robust_map(X[np.setdiff1d(np.arange(len(y)), ml.folds(_,0,9)[0])), X[ml.folds(_,0,9)[0]], 0)
print("lab", lab.shape)
gtr = lab
name = ml.name_groups(gtr, y[np.setdiff1d(np.arange(len(y)), ml.folds(_,0,9)[0]))
print("name", name, "type", type(name), "shape", np.asarray(name).shape)
print("hits all", (name==y[ml.folds(_,0,9)[0]]).sum(), "hits craw", (name==2).sum())
print("hits per task", {int(v): int((name==v).sum()) for v in range(7)})
