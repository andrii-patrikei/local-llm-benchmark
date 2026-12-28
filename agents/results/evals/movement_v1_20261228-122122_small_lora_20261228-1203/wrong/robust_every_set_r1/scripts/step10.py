import numpy as np, movement_lab as ml
X,_,_ = ml.load("rqa")
print(X.shape)
print(np.arange(len(X)))
tr = np.arange(len(X))
print(X[tr].shape)
print(X[tr, 0].shape)
print(np.asarray(X[tr, 0]).shape)
print(np.asarray(X[tr, 0]).shape)
