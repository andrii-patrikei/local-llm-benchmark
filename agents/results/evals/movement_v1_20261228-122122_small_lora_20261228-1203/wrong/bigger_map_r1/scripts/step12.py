import movement_lab as ml
import numpy as np
X, y, child = ml.load('rqa')
print('X', X.shape, 'y', y.shape)
Z, W = ml.robust_map(X, seed=1)
print('Z', Z.shape, 'W', W.shape)
a = ml.robust_links(Z, W, 1)
print('5x5', a.sum())
b = ml.robust_links(Z, W, 1, size=12)
print('12x12', b.sum())
print('diff', b.sum()-a.sum())
print('5x5 mean', a.mean(), '12x12 mean', b.mean())
