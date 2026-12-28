import movement_lab as ml
import inspect
print(inspect.signature(ml.load))
print(inspect.signature(ml.score))
print(inspect.signature(ml.train_map))
print(inspect.signature(ml.standardize))
print(inspect.signature(ml.robust_map))
print(inspect.signature(ml.robust_links))
print(inspect.signature(ml.kmeans))
print(inspect.signature(ml.spectral_7))
print(inspect.signature(ml.read_prototypes))
print(inspect.signature(ml.read_links))
print(inspect.signature(ml.name_groups))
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
