import movement_lab as ml, numpy as np
X,y,_ = ml.load('spectr')
print("child", _, "dtype", _.dtype, "unique", np.unique(_, return_counts=True)[:2])
print("folds(0,0,9) types", [type(x) for x in ml.folds(_,0,9)], [len(x) for x in ml.folds(_,0,9)])
print("tr", np.setdiff1d(np.arange(len(y)), ml.folds(_,0,9)[0]), "te", ml.folds(_,0,9)[0])
