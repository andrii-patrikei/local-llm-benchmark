import numpy as np, som_lab as sl
X,Xz,y=sl.load_iris()
print(X.shape, Xz.shape, y[:10])
W,info=sl.train_som(Xz, seed=42)
print(sl.evaluate(Xz,W,y,8,5))
