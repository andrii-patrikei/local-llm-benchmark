import movement_lab as ml, inspect
print([x for x in dir(ml) if not x.startswith('_')])
print(inspect.signature(ml.load))
print(inspect.signature(ml.folds))
print(inspect.signature(ml.score))
X, y, child = ml.load('rqa')
print('X', X.shape, 'y', y.shape, 'child', child)
seeds = list(range(5))
for seed in seeds:
    print('seed', seed)
    print('robust_map', ml.score(ml.robust_map, seeds=(seed,), seed=seed))
    print('vote_links', ml.score(ml.vote_links, seeds=(seed,), seed=seed))
