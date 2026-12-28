import movement_lab as ml
import inspect
print(inspect.signature(ml.robust_map))
print(inspect.signature(ml.robust_links))
Z, W = ml.robust_map(X, seed=1)
print('Z', Z.shape, 'W', W.shape)
Z, W = ml.robust_map(X, seed=1, size=12)
print('Z size12', Z.shape, 'W', W.shape)
print('folds12', len(ml.folds(X, 1, k=9)))
a = ml.robust_links(Z, W, 1)
b = ml.robust_links(Z, W, 1, size=12)
print('seed1 5x5', a.sum(), '12x12', b.sum(), 'diff', b.sum()-a.sum())
print('5x5 mean', a.mean(), '12x12 mean', b.mean(), 'paired diff mean', (b.sum()-a.sum()).mean())
