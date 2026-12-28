import movement_lab as ml, inspect
print(inspect.signature(ml.score))
print(inspect.signature(ml.train_map))
print(inspect.signature(ml.lattice))
print(inspect.signature(ml.dist))
print(inspect.signature(ml.name_groups))
print(inspect.signature(ml.read_prototypes))
print(inspect.signature(ml.read_links))
X,_c = ml.load("rqa")
print(X.shape, "y range", X["rqa"].min(), X["rqa"].max(), "mean", X["rqa"].mean())
seeds=[(1),(2),(3),(4),(5)]
for r in ["rqa","autocorr","spectr","mix","tsfresh"]:
    print(r, "baseline mean", ml.score(ml.robust_map, seeds=r)[:2])
