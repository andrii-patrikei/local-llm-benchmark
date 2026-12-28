import numpy as np, som_lab as sl
X,Xz,y=sl.load_iris()
print("shapes", X.shape, Xz.shape, np.unique(y))
W,info=sl.train_som(Xz, seed=42)
print("base W", W.shape, "info W0", info["W0"].shape)
print(sl.evaluate(Xz,W,y,8,5))
print("initial_weights check", sl.initial_weights(Xz,8,5,"data",42))
