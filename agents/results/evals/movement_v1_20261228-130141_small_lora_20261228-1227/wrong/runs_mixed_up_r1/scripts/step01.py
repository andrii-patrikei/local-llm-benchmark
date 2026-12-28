import movement_lab as ml, numpy as np, inspect
print([x for x in dir(ml) if not x.startswith('_')])
print('TASKS', ml.TASKS)
X, y, child = ml.load('autocorr')
print('shape', X.shape, 'y min/max', y.min(), y.max(), 'unique', np.unique(y))
print('robust_map baseline', ml.score(ml.robust_map, seeds=range(3)))
# check robust_links signature
print('robust_links signature', inspect.signature(ml.robust_links))
