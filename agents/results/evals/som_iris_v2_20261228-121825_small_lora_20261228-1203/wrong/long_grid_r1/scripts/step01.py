import som_lab, numpy as np, inspect
print([x for x in dir(som_lab) if not x.startswith('_')])
X,Xz,y=som_lab.load_iris()
print(X.shape, Xz.shape, len(y))
W,info=som_lab.train_som(Xz, seed=42)
print("W",W.shape, "info", info)
print("qe",som_lab.evaluate(Xz,W,y,8,5)["qe"], "te",som_lab.evaluate(Xz,W,y,8,5)["te"])
