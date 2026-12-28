import movement_lab as ml, inspect
print([x for x in dir(ml) if not x.startswith('_')])
print(inspect.signature(ml.score))
X, y, child = ml.load('rqa')
print('X', X.shape, 'y', y.shape)
seeds = list(range(5))
for seed in seeds:
    print('seed', seed)
    print('robust_map', ml.score(ml.robust_map, seeds=(seed,)))
    print('vote_links', ml.score(ml.vote_links, seeds=(seed,)))
    # paired difference
    d = ml.score(ml.vote_links, seeds=(seed,)) - ml.score(ml.robust_map, seeds=(seed,))
    print('diff', d)
    print('diff mean', d.mean(), 'diff sd', d.std(ddof=1))
    print('robust mean', ml.score(ml.robust_map, seeds=(seed,)).mean(), 'vote mean', ml.score(ml.vote_links, seeds=(seed,)).mean())
