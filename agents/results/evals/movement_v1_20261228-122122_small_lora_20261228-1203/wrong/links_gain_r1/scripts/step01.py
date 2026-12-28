import movement_lab as ml, numpy as np
print([x for x in dir(ml) if not x.startswith('_')])
X, y, child = ml.load('rqa')
print(X.shape, y.shape, child)
seeds = list(range(5))
for seed in seeds:
    print("seed", seed, "baseline mean", ml.score(ml.robust_map, seeds=(seed), k=9)[:3])
# inspect robust_links signature
print(ml.score.__doc__)
print(ml.links.__doc__)
print(ml.dist.__doc__)
