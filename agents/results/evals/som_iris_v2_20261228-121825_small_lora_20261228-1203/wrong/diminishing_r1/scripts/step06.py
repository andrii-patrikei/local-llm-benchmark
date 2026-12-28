import numpy as np
from som_lab import load_iris, train_som, train_many, evaluate
X, Xz, y = load_iris()
print("shapes", Xz.shape, y.shape)
W, info = train_som(Xz, seed=42)
print("baseline", {k: round(float(v),4) if isinstance(v,(float,np.floating)) else v for k,v in evaluate(Xz,W,y,8,5).items()})
r5 = train_many(Xz, seeds=range(5000))
print("5k", {k: round(float(evaluate(Xz,r5,y,8,5)[k].mean()),4) for k in evaluate(Xz,r5,y,8,5).keys()})
r10 = train_many(Xz, seeds=range(10000))
print("10k", {k: round(float(evaluate(Xz,r10,y,8,5)[k].mean()),4) for k in evaluate(Xz,r10,y,8,5).keys()})
print("diff", round(float((evaluate(Xz,r10,y,8,5)["qe"].mean()) - evaluate(Xz,r5,y,8,5)["qe"].mean()),4))
print("5k drop mean", round(float(evaluate(Xz,r5,y,8,5)["qe"].mean()),4), "10k drop mean", round(float(evaluate(Xz,r10,y,8,5)["qe"].mean()),4))
