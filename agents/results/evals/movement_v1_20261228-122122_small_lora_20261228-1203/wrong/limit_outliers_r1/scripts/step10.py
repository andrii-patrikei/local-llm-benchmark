import importlib, movement_lab as ml
print(ml.__file__)
print([x for x in dir(ml) if 'load' in x.lower()])
print(ml.load.__doc__[:600])
import inspect
print(inspect.signature(ml.load))
print(inspect.getsource(ml.load)[:2000])
X,_c = ml.load("rqa")
print(type(X), len(X), len(_c))
print("y", X["rqa"].min(), X["rqa"].max(), X["rqa"].mean())
seeds=[(1),(2),(3),(4),(5)]
for r in ["rqa","autocorr","spectr","mix","tsfresh"]:
    print(r, "baseline mean", ml.score(ml.robust_map, seeds=r)[:2])
def clip(x):
    return np.clip(x, -3, 3)
print("clip rqa mean", clip(X["rqa"]).mean(), "min", clip(X["rqa"]).min(), "max", clip(X["rqa"]).max())
print("clip baseline mean", ml.score(ml.robust_map, seeds=(1,))[:2])
