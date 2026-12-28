import importlib, numpy as np, movement_lab as ml
print([x for x in dir(ml) if not x.startswith('_')])
print('f', ml.load("rqa"))
X,_c = ml.load("rqa")
print(type(X), type(_c), len(X), len(_c))
print("X[0] shape", X[0].shape, "first row", X[0])
print("y", X["rqa"].min(), X["rqa"].max(), X["rqa"].mean())
print("child", X["child"][0] if X["child"] else "empty")
seeds=[(1),(2),(3),(4),(5)]
for r in ["rqa","autocorr","spectr","mix","tsfresh"]:
    print(r, "baseline mean", ml.score(ml.robust_map, seeds=r)[:2])
def clip(x):
    return np.clip(x, -3, 3)
print("clip rqa mean", clip(X["rqa"]).mean(), "min", clip(X["rqa"]).min(), "max", clip(X["rqa"]).max())
print("clip baseline mean", ml.score(ml.robust_map, seeds=(1,))[:2])
