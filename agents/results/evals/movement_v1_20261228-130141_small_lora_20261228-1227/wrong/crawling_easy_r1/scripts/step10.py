import movement_lab as ml, numpy as np
X,y,_ = ml.load('spectr')
te = ml.folds(_,0,9)[0]
print("te", len(te), "tr", len(np.setdiff1d(np.arange(len(y)), te)))
lab,_ = ml.robust_map(X[np.setdiff1d(np.arange(len(y)), te)], X[te], 0)
print("lab", lab.shape)
name = ml.name_groups(lab, y[np.setdiff1d(np.arange(len(y)), te)])
print("name", name.shape, "y[te]", y[te].shape)
print("hits all", (name==y[te]).sum(), "hits craw", (name==2).sum(), "name unique", np.unique(name))
