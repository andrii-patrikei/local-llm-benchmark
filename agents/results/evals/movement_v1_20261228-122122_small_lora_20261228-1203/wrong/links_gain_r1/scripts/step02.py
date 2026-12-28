import movement_lab as ml, numpy as np
print([x for x in dir(ml) if not x.startswith('_')])
X, y, child = ml.load('rqa')
print(X.shape, y.shape, child)
seeds = list(range(5))
print("seed", seeds[0], "baseline mean", ml.score(ml.robust_map, seeds=(seeds[0]), k=9)[:3])
print("seed", seeds[0], "baseline mean", ml.score(ml.robust_map, seeds=(seeds[0])), ml.score(ml.robust_links, seeds=(seeds[0]), k=9)[:3])
