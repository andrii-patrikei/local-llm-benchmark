import importlib, movement_lab as ml
print([x for x in dir(ml) if not x.startswith('_')])
print('f', ml.load("rqa"))
importlib.reload(ml)
print('f', ml.load("rqa"))
X,_c = ml.load("rqa")
print(X.shape, len(X.columns), X.columns)
print("y", X["rqa"].min(), X["rqa"].max(), X["rqa"].mean())
seeds=[(1),(2),(3),(4),(5)]
for r in ["rqa","autocorr","spectr","mix","tsfresh"]:
    print(r, "baseline mean", ml.score(ml.robust_map, seeds=r)[:2])
def clip(x):
    return np.clip(x, -3, 3)
print("clip rqa mean", clip(X["rqa"]).mean(), "min", clip(X["rqa"]).min(), "max", clip(X["rqa"]).max())
print("clip baseline mean", ml.score(ml.robust_map, seeds=(1,))[:2])
