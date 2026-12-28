import movement_lab as ml, numpy as np
y,_,_ = ml.load('spectr')
print("y", y.shape, "child", y.dtype)
print("folds(0,0,9) types", [type(x) for x in ml.folds(y,0,9)], [len(x) for x in ml.folds(y,0,9)])
print("tr", type(np.setdiff1d(np.arange(len(y)), ml.folds(y,0,9)[0])), np.setdiff1d(np.arange(len(y)), ml.folds(y,0,9)[0]), "te", ml.folds(y,0,9)[0])
print("tr shape", np.setdiff1d(np.arange(len(y)), ml.folds(y,0,9)[0]).shape)
